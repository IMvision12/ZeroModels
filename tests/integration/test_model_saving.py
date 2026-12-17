import h5py
import keras
import numpy as np
import pytest
from keras import ops

from tests.base.model_test_registry import (
    MODEL_TEST_CONFIGS,
    create_test_input,
    get_cached_model,
    import_model_class,
    instantiate_model,
)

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
