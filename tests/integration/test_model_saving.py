import importlib
import inspect

import h5py
import keras
import numpy as np
import pytest
from keras import layers, ops

from tests.base.model_test_registry import (
    MODEL_TEST_CONFIGS,
    create_test_input,
    get_cached_model,
    import_model_class,
    instantiate_model,
)
from zeromodels.base.base_position import (
    GridPositionEmbedding,
    PatchMixingDense,
    resample_grid,
)
from zeromodels.conversion import copy_weights_by_path_suffix

MODEL_IDS = list(MODEL_TEST_CONFIGS.keys())
SKIP_SAVING = {
    "DeepseekVLHybridConditionalGenerate",
}


def _to_numpy(tensor):
    return ops.convert_to_numpy(tensor)


def _assert_outputs_close(original, loaded, model_name, rtol=1e-5, atol=1e-5):
    if isinstance(original, dict):
        for key in original:
            np.testing.assert_allclose(
                _to_numpy(original[key]),
                _to_numpy(loaded[key]),
                rtol=rtol,
                atol=atol,
                err_msg=f"{model_name}[{key}] output mismatch after save/load",
            )
    elif isinstance(original, (list, tuple)):
        for i in range(len(original)):
            np.testing.assert_allclose(
                _to_numpy(original[i]),
                _to_numpy(loaded[i]),
                rtol=rtol,
                atol=atol,
                err_msg=f"{model_name}[{i}] output mismatch after save/load",
            )
    else:
        np.testing.assert_allclose(
            _to_numpy(original),
            _to_numpy(loaded),
            rtol=rtol,
            atol=atol,
            err_msg=f"{model_name} output mismatch after save/load",
        )


@pytest.mark.saving
@pytest.mark.parametrize("model_name", MODEL_IDS)
def test_save_weights_h5_roundtrip(model_name, tmp_path):
    if model_name in SKIP_SAVING:
        pytest.skip(f"{model_name} is subclassed; load_weights needs a built model")
    config = MODEL_TEST_CONFIGS[model_name]
    model = get_cached_model(config)
    input_data = create_test_input(config, model=model)

    original_output = model(input_data)

    weights_path = str(tmp_path / f"{model_name}.weights.h5")
    model.save_weights(weights_path)

    fresh_model = instantiate_model(config)
    if not fresh_model.built:
        # Subclassed models materialize weights on first call; build the
        # fresh instance the same way before loading into it.
        fresh_model(input_data)
    fresh_model.load_weights(weights_path)

    loaded_output = fresh_model(input_data)
    _assert_outputs_close(original_output, loaded_output, model_name)


# One model per layer that resizes its position weights on load, with the (H, W, C)
# image size (and any other kwargs) the weights are saved at and loaded into.
RESIZED_ON_LOAD = {
    "BeitImageClassify": ({"image_size": 32}, {"image_size": 64}),
    "BeitSemanticSegment": ({"image_size": 64}, {"image_size": 128}),
    "DeepseekVLConditionalGenerate": ({"image_size": 32}, {"image_size": 64}),
    "DeepseekVLHybridConditionalGenerate": ({"image_size": 32}, {"image_size": 64}),
    "Gemma3ConditionalGenerate": ({"image_size": 32}, {"image_size": 64}),
    "Glm4vConditionalGenerate": ({"image_size": 32}, {"image_size": 64}),
    "Glm4vMoeConditionalGenerate": ({"image_size": 32}, {"image_size": 64}),
    "InternVLConditionalGenerate": ({"image_size": 32}, {"image_size": 64}),
    "JanusConditionalGenerate": ({"image_size": 32}, {"image_size": 64}),
    "LevitImageClassify": ({"image_size": 64}, {"image_size": 128}),
    "MLPMixerImageClassify": ({"image_size": (32, 32, 3)}, {"image_size": (64, 64, 3)}),
    "ResMLPImageClassify": ({"image_size": (32, 32, 3)}, {"image_size": (64, 64, 3)}),
    "SwinV2ImageClassify": ({"image_size": (64, 64, 3)}, {"image_size": (128, 128, 3)}),
    "Tipsv2DptDensePredict": ({"image_size": (28, 28, 3)}, {"image_size": (56, 56, 3)}),
    "CaiTImageClassify": ({"image_size": (32, 32, 3)}, {"image_size": (64, 64, 3)}),
    "CLIPModel": ({"image_size": (32, 32, 3)}, {"image_size": (64, 64, 3)}),
    "EfficientFormerImageClassify": (
        {"image_size": (64, 64, 3)},
        {"image_size": (128, 128, 3)},
    ),
    "EoMTUniversalSegment": ({"image_size": 64}, {"image_size": 128}),
    "MaxViTImageClassify": (
        {"image_size": (64, 64, 3), "window_size": 2},
        {"image_size": (128, 128, 3), "window_size": 4},
    ),
    "OwlViTDetect": ({"image_size": 64}, {"image_size": 128}),
    "Owlv2Detect": ({"image_size": 64}, {"image_size": 128}),
    "PvtImageClassify": ({"image_size": (32, 32, 3)}, {"image_size": (64, 64, 3)}),
    "SAMPromptableSegment": (
        {"image_size": (64, 64, 3)},
        {"image_size": (128, 128, 3)},
    ),
    "SAM2PromptableSegment": (
        {"image_size": (64, 64, 3)},
        {"image_size": (128, 128, 3)},
    ),
    "SigLIPModel": ({"image_size": (32, 32, 3)}, {"image_size": (64, 64, 3)}),
    "ViTImageClassify": ({"image_size": (32, 32, 3)}, {"image_size": (64, 64, 3)}),
}


def _build_for_layout(model_name, overrides, data_format):
    keras.config.set_image_data_format(data_format)
    config = MODEL_TEST_CONFIGS[model_name]
    kwargs = {**config["init_kwargs"], **overrides}
    size = kwargs.get("image_size")
    if data_format == "channels_first" and isinstance(size, tuple):
        kwargs["image_size"] = (size[2], size[0], size[1])
    return import_model_class(config)(**kwargs)


def _saved_arrays(model, path):
    """Every array ``model`` saves, keyed by its place in the weights file."""
    model.save_weights(path)
    arrays = {}

    def visit(name, item):
        if isinstance(item, h5py.Dataset):
            arrays[name] = item[()]

    with h5py.File(path, "r") as f:
        f.visititems(visit)
    return arrays


@pytest.mark.saving
@pytest.mark.parametrize("model_name", list(RESIZED_ON_LOAD))
def test_load_weights_at_another_image_size(model_name, tmp_path):
    """Weights resized on load are the same whatever the global image layout."""
    small, large = RESIZED_ON_LOAD[model_name]
    path = str(tmp_path / "model.weights.h5")
    original = keras.config.image_data_format()
    loaded = {}
    try:
        source = _build_for_layout(model_name, small, "channels_last")
        rng = np.random.default_rng(0)
        for w in source.weights:
            if "float" in str(w.dtype):
                w.assign(rng.standard_normal(w.shape).astype("float32"))
        saved = _saved_arrays(source, path)
        for data_format in ("channels_last", "channels_first"):
            model = _build_for_layout(model_name, large, data_format)
            model.load_weights(path)
            loaded[data_format] = _saved_arrays(
                model, str(tmp_path / f"{data_format}.weights.h5")
            )
    finally:
        keras.config.set_image_data_format(original)

    last, first = loaded["channels_last"], loaded["channels_first"]
    assert saved.keys() == last.keys() == first.keys()
    assert any(saved[k].shape != last[k].shape for k in saved), (
        "no weight changed shape, so nothing was resized"
    )
    for key, value in last.items():
        np.testing.assert_allclose(first[key], value, atol=1e-6, err_msg=key)


# Classes whose weights are copied out of the bigger class that owns the hub repo.
COPIED_FROM_SIBLING = {
    "BeitModel": "BeitImageClassify",
    "CaiTModel": "CaiTImageClassify",
    "CLIPVisionModel": "CLIPModel",
    "EfficientFormerModel": "EfficientFormerImageClassify",
    "LevitModel": "LevitImageClassify",
    "MaxViTModel": "MaxViTImageClassify",
    "MLPMixerModel": "MLPMixerImageClassify",
    "PvtModel": "PvtImageClassify",
    "ResMLPModel": "ResMLPImageClassify",
    "SigLIPVisionModel": "SigLIPModel",
    "SwinModel": "SwinImageClassify",
    "SwinV2Model": "SwinV2ImageClassify",
    "Tipsv2DptDepthEstimation": "Tipsv2DptDensePredict",
    "ViTModel": "ViTImageClassify",
}


@pytest.mark.saving
@pytest.mark.parametrize("resized", [False, True], ids=["same_size", "resized"])
@pytest.mark.parametrize("name", list(COPIED_FROM_SIBLING))
def test_copy_weights_from_sibling(name, resized):
    """``BeitModel.from_weights`` and the like must not leave weights at their init."""
    config = MODEL_TEST_CONFIGS[COPIED_FROM_SIBLING[name]]
    source = import_model_class(config)(**config["init_kwargs"])
    cls = getattr(importlib.import_module(config["module"]), name)
    accepted = inspect.signature(cls.__init__).parameters
    kwargs = {k: v for k, v in config["init_kwargs"].items() if k in accepted}
    if resized:
        size = kwargs["image_size"]
        kwargs["image_size"] = (
            size * 2 if isinstance(size, int) else (size[0] * 2, size[1] * 2, size[2])
        )
        if name == "MaxViTModel":
            kwargs["window_size"] *= 2
    assert copy_weights_by_path_suffix(source, cls(**kwargs)) == []


def _in_model(layer, input_shape):
    inputs = layers.Input(input_shape)
    return keras.Model(inputs, layer(inputs))


@pytest.mark.saving
@pytest.mark.parametrize("in_size, out_size", [(4, 8), (6, 4), (14, 24)])
def test_resample_grid_matches_torch(in_size, out_size):
    torch = pytest.importorskip("torch")
    grid = np.random.default_rng(0).standard_normal((in_size, in_size, 3))
    for method, antialias in (
        ("bilinear", False),
        ("bilinear", True),
        ("bicubic", False),
    ):
        expected = torch.nn.functional.interpolate(
            torch.tensor(grid).permute(2, 0, 1)[None],
            size=(out_size, out_size),
            mode=method,
            antialias=antialias,
            align_corners=False,
        )
        np.testing.assert_allclose(
            resample_grid(grid, (out_size, out_size), method, antialias),
            expected[0].permute(1, 2, 0).numpy(),
            atol=1e-5,
        )


@pytest.mark.saving
def test_grid_position_embedding_resizes_on_load(tmp_path):
    path = str(tmp_path / "p.weights.h5")
    source, target = GridPositionEmbedding(16, 5), GridPositionEmbedding(64, 5)
    source_model, target_model = _in_model(source, (1,)), _in_model(target, (1,))
    values = np.random.default_rng(0).standard_normal((16, 5)).astype("float32")
    source.embeddings.assign(values)
    source_model.save_weights(path)
    target_model.load_weights(path)
    expected = resample_grid(values.reshape(4, 4, 5), (8, 8), "bicubic")
    np.testing.assert_allclose(
        _to_numpy(target.embeddings), expected.reshape(64, 5), atol=1e-6
    )


@pytest.mark.saving
def test_patch_mixing_dense_resizes_on_load(tmp_path):
    """Patches that all look alike mix to the resized output of the trained layer."""
    path = str(tmp_path / "m.weights.h5")
    # Loads what a plain Dense saved: hosted weights predate the class.
    source, target = layers.Dense(16), PatchMixingDense(48, grid=(6, 8))
    source_model, target_model = _in_model(source, (5, 16)), _in_model(target, (5, 48))
    rng = np.random.default_rng(0)
    for w in source.weights:
        w.assign(rng.standard_normal(w.shape).astype("float32"))
    source_model.save_weights(path)
    with pytest.warns(UserWarning, match="fine-tuned"):
        target_model.load_weights(path)
    x = rng.standard_normal((1, 5, 1)).astype("float32")
    trained = _to_numpy(source(np.repeat(x, 16, axis=-1)))[0]
    resized = _to_numpy(target(np.repeat(x, 48, axis=-1)))[0]
    expected = resample_grid(trained.T.reshape(4, 4, 5), (6, 8), antialias=True)
    np.testing.assert_allclose(resized.T, expected.reshape(48, 5), atol=1e-4)
