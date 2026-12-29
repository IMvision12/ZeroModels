import numpy as np
import pytest
from keras import layers, ops


def test_mxfp4_quantize_is_exact_inverse_of_dequant():
    """``quantize_to_mxfp4`` inverts ``dequantize_mxfp4`` value-for-value on the
    MXFP4 lattice, and rounds arbitrary floats to the nearest FP4 grid point.

    The dequant is a byte-exact port of HF ``convert_moe_packed_tensors``, so a
    zero round-trip pins the quantizer to the same values HF's downcast produces
    on every representable point (no GPU triton kernel needed to check).
    """
    from zeromodels.quantization.mxfp4_quantize import (
        FP4_VALUES,
        dequantize_mxfp4,
        quantize_to_mxfp4,
    )

    rng = np.random.default_rng(0)
    blocks = rng.integers(0, 256, (4, 64, 4, 16), dtype=np.uint8)
    scales = rng.integers(110, 140, (4, 64, 4), dtype=np.uint8)
    lattice = ops.convert_to_numpy(dequantize_mxfp4(blocks, scales))
    b2, s2 = quantize_to_mxfp4(ops.convert_to_tensor(lattice))
    reconstructed = ops.convert_to_numpy(dequantize_mxfp4(b2, s2))
    np.testing.assert_array_equal(lattice, reconstructed)

    # Arbitrary floats: dequant(quant(w)) is the closest lattice point at the
    # block's chosen scale (round-to-nearest, matching HF).
    w = (rng.standard_normal((8, 256)) * 3).astype("float32")
    bq, sq = quantize_to_mxfp4(ops.convert_to_tensor(w))
    wq = ops.convert_to_numpy(dequantize_mxfp4(bq, sq))
    fp4 = np.asarray(FP4_VALUES, "float32")
    scale = 2.0 ** (ops.convert_to_numpy(sq).astype(np.int32) - 127)
    candidates = fp4[None, None, None, :] * scale[..., None, None]
    blocks_of_w = w.reshape(8, 256 // 32, 32)
    nearest = np.take_along_axis(
        candidates,
        np.argmin(np.abs(blocks_of_w[..., None] - candidates), axis=-1)[..., None],
        axis=-1,
    )[..., 0].reshape(8, 256)
    np.testing.assert_allclose(wq, nearest)


def _timm_families():
    """Family dir names whose ``*_model.py`` defines a ``transfer_from_timm``."""
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2] / "zeromodels" / "models"
    return sorted(
        p.parent.name
        for p in root.glob("*/*_model.py")
        if "def transfer_from_timm" in p.read_text(encoding="utf-8", errors="ignore")
    )


@pytest.mark.parametrize("family", _timm_families())
def test_timm_conversion_path_is_wired(family):
    """Each timm-ported family exposes its converter's arch table and builds through
    the on-the-fly ``hf:timm/...`` path (guards ZOO-1: both documented calls raised).

    Network-free: ``load_weights=False`` exercises variant inference + build without
    downloading a checkpoint.
    """
    import importlib
    import inspect

    module = importlib.import_module(f"zeromodels.models.{family}")
    cls = next(
        (
            obj
            for name in getattr(module, "__all__", dir(module))
            if inspect.isclass(obj := getattr(module, name, None))
            and getattr(obj, "HF_MODEL_TYPE", "x") is None
            and hasattr(obj, "timm_model_configs")
            and obj.timm_model_configs()
        ),
        None,
    )
    assert cls is not None, f"{family}: no timm-loadable class with a resolvable arch"

    configs = cls.timm_model_configs()
    assert configs, f"{cls.__name__}.timm_model_configs() is empty"
    variant = sorted(configs)[0]
    # `from_weights("hf:<repo>", variant=...)`: explicit variant.
    assert isinstance(
        cls.from_weights("hf:test/repo", variant=variant, load_weights=False), cls
    )
    # `from_weights("hf:timm/<id>")`: variant inferred from the repo tail.
    assert isinstance(
        cls.from_weights(f"hf:timm/{variant}.pretrained", load_weights=False), cls
    )


@pytest.mark.parametrize(
    "module, cls_name, repo, variant",
    [
        *(
            ("vgg", "VGGImageClassify", f"timm/vgg{n}{bn}.tv_in1k", f"vgg{n}{bn}")
            for n in (11, 13, 16, 19)
            for bn in ("", "_bn")
        ),
        *(
            ("pit", "PiTImageClassify", f"timm/pit_{s}{d}_224.in1k", f"pit_{s}{d}")
            for s in ("xs", "ti", "s", "b")
            for d in ("", "_distilled")
        ),
    ],
)
def test_timm_repo_picks_the_most_specific_variant(module, cls_name, repo, variant):
    import importlib

    cls = getattr(importlib.import_module(f"zeromodels.models.{module}"), cls_name)
    configs = cls.timm_model_configs()
    assert cls._timm_config(repo) == configs[variant]
    # an explicit variant wins over the repo's name
    other = next(name for name in configs if name != variant)
    assert cls._timm_config(repo, other) == configs[other]


@pytest.mark.parametrize("variant", [None, "vgg12"])
def test_unknown_timm_variant_is_refused(variant):
    from zeromodels.models.vgg import VGGImageClassify

    with pytest.raises(ValueError, match="Available variants.*vgg11"):
        VGGImageClassify.from_weights("hf:someone/my-model", variant=variant)


@pytest.mark.parametrize("units, source", [(1, 1000), (2, 1000), (10, 1)])
def test_skip_mismatch_skips_a_new_head_of_any_size(units, source):
    from zeromodels.conversion.weight_transfer_util import (
        skip_mismatched_weights,
        transfer_weights,
    )

    head = layers.Dense(units, name="head")
    head.build((None, 8))
    before = [ops.convert_to_numpy(w) for w in head.weights]
    checkpoint = {
        "kernel": np.ones((source, 8), "float32"),
        "bias": np.ones((source,), "float32"),
    }
    with skip_mismatched_weights() as skipped:
        for w in head.weights:
            transfer_weights(w.name, w, checkpoint[w.name])
    assert skipped == ["kernel", "bias"]
    for w, old in zip(head.weights, before):
        np.testing.assert_array_equal(ops.convert_to_numpy(w), old)

    with pytest.raises(Exception):
        transfer_weights("bias", head.bias, checkpoint["bias"])


def test_image_to_image_refuses_a_strength_without_steps():
    from tests.base.model_test_registry import MODEL_TEST_CONFIGS, import_model_class

    config = MODEL_TEST_CONFIGS["ZMDiffusion_stable_diffusion"]
    model = import_model_class(config)(**config["init_kwargs"])

    def run(**kwargs):
        return model.generate(
            np.ones((1, 16), "int32"),
            latents=np.ones((1, 8, 8, 4), "float32"),
            guidance_scale=1.0,
            output_type="latent",
            seed=0,
            **kwargs,
        )

    with pytest.raises(ValueError, match="strength=0.01 leaves no timesteps"):
        run(strength=0.01, num_inference_steps=50)
    with pytest.raises(ValueError, match="denoising_start=1.0 leaves no timesteps"):
        run(denoising_start=1.0, num_inference_steps=4)
    assert tuple(run(strength=0.25, num_inference_steps=4).shape) == (1, 8, 8, 4)
