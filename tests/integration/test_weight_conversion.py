"""``from_weights("hf:...")`` on a Hub that is a local folder: nothing is downloaded."""

import json
import warnings
from pathlib import Path

import keras
import numpy as np
import pytest
from huggingface_hub.utils import EntryNotFoundError
from keras import layers, ops

from tests.base.model_test_registry import (
    MODEL_TEST_CONFIGS,
    create_test_input,
    get_cached_model,
    instantiate_model,
)
from tests.zeroload.conftest import write_safetensors
from zeromodels.base import BaseModel
from zeromodels.base.base_mixin import inference_scope
from zeromodels.conversion import hf_download_utils
from zeromodels.conversion.hf_download_utils import download_hf_state_dict
from zeromodels.conversion.weight_transfer_util import transfer_weights
from zeromodels.conversion.zeroload import Checkpoint, build_and_load, ready
from zeromodels.conversion.zeroload.skeleton import unbuilt

COMMIT = "0123456789" * 4


class Toy(BaseModel):
    HF_MODEL_TYPE = "toy"

    def __init__(self, dim=8, vocab=16, **kwargs):
        ids = layers.Input((None,), dtype="int32")
        x = layers.Embedding(vocab, dim, name="embedding")(ids)
        x = layers.Dropout(0.5, name="dropout")(x)
        x = layers.Dense(dim, name="dense")(x)
        x = layers.BatchNormalization(name="norm")(x)
        super().__init__(ids, layers.Dense(vocab, name="head")(x), **kwargs)

    @classmethod
    def config_from_hf(cls, hf_config):
        return {"dim": hf_config["dim"], "vocab": hf_config["vocab"]}

    @classmethod
    def transfer_from_hf(cls, model, state_dict):
        for w in model.weights:
            layer, name = w.path.split("/")[-2:]
            if layer != "norm":
                name = "bias" if name == "bias" else "weight"
                transfer_weights(w.path, w, state_dict[f"{layer}.{name}"])


def toy_state(rng, dim=8, vocab=16):
    shapes = {
        "embedding.weight": (vocab, dim),
        "dense.weight": (dim, dim),
        "dense.bias": (dim,),
        "head.weight": (vocab, dim),
        "head.bias": (vocab,),
    }
    return {k: rng.normal(size=s).astype("float32") for k, s in shapes.items()}


class Hub:
    """Serves the files of one repo from a snapshot folder like that of the cache."""

    def __init__(self, folder):
        self.folder = folder / "snapshots" / COMMIT
        self.folder.mkdir(parents=True)
        self.fetched = []
        self.write("config.json", {"model_type": "toy", "dim": 8, "vocab": 16})

    def write(self, name, content):
        (self.folder / name).write_text(json.dumps(content), "utf-8")

    def download(self, repo, name, token=None, revision=None):
        assert revision in (None, COMMIT)
        if not (self.folder / name).exists():
            raise EntryNotFoundError(name)
        self.fetched.append(name)
        return str(self.folder / name)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    hub = Hub(tmp_path)
    for module in ("base.base_mixin", "conversion.hf_download_utils"):
        monkeypatch.setattr(f"zeromodels.{module}.hf_hub_download", hub.download)
    return hub


@pytest.fixture
def state():
    return toy_state(np.random.default_rng(0))


def shard(hub, state):
    names = list(state)
    parts = {"model-1.safetensors": names[:2], "model-2.safetensors": names[2:]}
    for file, part in parts.items():
        write_safetensors(hub.folder / file, {n: state[n] for n in part})
    size = sum(array.nbytes for array in state.values())
    index = {"weight_map": {n: f for f, part in parts.items() for n in part}}
    index["metadata"] = {"total_size": size}
    hub.write("model.safetensors.index.json", index)


def check(model, state):
    values = {w.path: ops.convert_to_numpy(w) for w in model.weights}
    want = {
        "embedding/embeddings": state["embedding.weight"],
        "dense/kernel": state["dense.weight"].T,
        "dense/bias": state["dense.bias"],
        "head/kernel": state["head.weight"].T,
        "head/bias": state["head.bias"],
        "norm/gamma": np.ones(8),  # not in the checkpoint: the initializer's
        "norm/moving_mean": np.zeros(8),
    }
    for path, array in want.items():
        np.testing.assert_array_equal(values[path], array, err_msg=path)


@pytest.mark.parametrize("kind", ["single", "sharded", "bin"])
def test_every_checkpoint_layout_loads(hub, state, kind):
    if kind == "single":
        write_safetensors(hub.folder / "model.safetensors", state)
    elif kind == "sharded":
        shard(hub, state)
    else:
        torch = pytest.importorskip("torch")
        tensors = {name: torch.from_numpy(array) for name, array in state.items()}
        torch.save(tensors, hub.folder / "pytorch_model.bin")
    check(Toy.from_weights("hf:org/toy"), state)
    # What the offline conversion scripts get: real arrays.
    arrays = download_hf_state_dict("org/toy")
    assert set(arrays) == set(state) and "missing" not in arrays
    for name, array in state.items():
        assert type(arrays[name]) is np.ndarray
        np.testing.assert_array_equal(arrays[name], array)


def test_the_loaded_model_is_an_ordinary_one(hub, state):
    write_safetensors(hub.folder / "model.safetensors", state)
    loaded, built = Toy.from_weights("hf:org/toy"), Toy()
    for a, b in zip(built.weights, loaded.weights, strict=True):
        a.assign(b)
        np.testing.assert_array_equal(
            ops.convert_to_numpy(a.value), ops.convert_to_numpy(b.value)
        )
    x = np.array([[3, 1, 4, 1]], "int32")
    # Not exactly equal: a weight left in its file has another memory layout, and torch
    # then adds up in another order.
    np.testing.assert_allclose(
        ops.convert_to_numpy(loaded(x)), ops.convert_to_numpy(built(x)), rtol=1e-5
    )
    assert all(v._value is not None for v in loaded.variables)
    # The seed of a dropout layer has to advance.
    first = ops.convert_to_numpy(loaded(x, training=True))
    assert (first != ops.convert_to_numpy(loaded(x, training=True))).any()
    if keras.backend.backend() == "torch":
        assert len(list(loaded.parameters())) == len(list(built.parameters()))


def test_load_dtype_and_quantization(hub, state):
    write_safetensors(hub.folder / "model.safetensors", state)
    model = Toy.from_weights("hf:org/toy", load_dtype="bfloat16")
    dense = model.get_layer("dense")
    assert keras.backend.standardize_dtype(dense.kernel.dtype) == "bfloat16"
    model = Toy.from_weights("hf:org/toy", quantization="int8")
    assert model._quantization_config.mode == "int8"


def test_skip_mismatch_leaves_a_new_head_at_its_initializer(hub, state, capsys):
    write_safetensors(hub.folder / "model.safetensors", state)
    with pytest.raises(ValueError):
        Toy.from_weights("hf:org/toy", vocab=5)
    model = Toy.from_weights("hf:org/toy", vocab=5, skip_mismatch=True)
    assert "left 3 weight(s)" in capsys.readouterr().out
    head = model.get_layer("head")
    assert head.kernel.shape == (8, 5)
    assert np.ptp(ops.convert_to_numpy(head.kernel)) > 0
    kernel = ops.convert_to_numpy(model.get_layer("dense").kernel)
    np.testing.assert_array_equal(kernel, state["dense.weight"].T)


def test_streaming(hub, state, monkeypatch, capsys):
    """``stream=True``, or too small a disk, reads the Hub and not the cache."""
    shard(hub, state)
    opened = []

    class Remote(Checkpoint):
        def __init__(self, source, revision="main", token=None, raw=False):
            if not Path(source).exists():
                opened.append((source, revision))
                source = hub.folder
            super().__init__(source, raw=raw)

    monkeypatch.setattr(hf_download_utils, "Checkpoint", Remote)
    monkeypatch.setattr(hf_download_utils, "try_to_load_from_cache", lambda *a, **k: 0)

    check(Toy.from_weights("hf:org/toy", stream=True), state)
    assert opened == [("org/toy", COMMIT)]
    assert hub.fetched == ["config.json"]

    check(Toy.from_weights("hf:org/toy"), state)
    assert len(opened) == 1 and "model-1.safetensors" in hub.fetched

    hub.fetched.clear()
    monkeypatch.setattr(hf_download_utils, "_free_disk", lambda: 100)
    check(Toy.from_weights("hf:org/toy"), state)
    assert len(opened) == 2 and "model-1.safetensors" not in hub.fetched
    assert "free disk space" in capsys.readouterr().out
    check(Toy.from_weights("hf:org/toy", stream=False), state)
    assert len(opened) == 2 and "model-1.safetensors" in hub.fetched


def test_ready_file(hub, state, tmp_path, monkeypatch):
    """The converted model stays on disk, where the next load finds it."""
    home = tmp_path / "home"
    monkeypatch.setattr("huggingface_hub.constants.HF_HOME", str(home))
    write_safetensors(hub.folder / "model.safetensors", state)
    if keras.backend.backend() == "torch":
        with pytest.warns(UserWarning, match="`ready_file` has no effect: PyTorch"):
            check(Toy.from_weights("hf:org/toy", ready_file=True), state)
        assert not home.exists()
        return
    check(Toy.from_weights("hf:org/toy"), state)
    assert not home.exists()  # not for so small a model
    for option in ({"ready_file": True}, {}):
        check(Toy.from_weights("hf:org/toy", **option), state)
        assert len(list(home.glob("zeromodels/*.weights"))) == 1
    monkeypatch.setattr(ready, "MINIMUM", 0)
    monkeypatch.setattr(ready, "_is_on_cpu", lambda: True)
    model = Toy.from_weights("hf:org/toy", ready_file=False, load_dtype="bfloat16")
    assert len(list(home.glob("zeromodels/*.weights"))) == 1
    model = Toy.from_weights("hf:org/toy", load_dtype="bfloat16")
    assert keras.backend.standardize_dtype(model.weights[0].dtype) == "bfloat16"
    assert len(list(home.glob("zeromodels/*.weights"))) == 2


def test_ready_file_of_a_pickle_checkpoint(hub, state):
    torch = pytest.importorskip("torch")
    if keras.backend.backend() == "torch":
        pytest.skip("has another warning")
    tensors = {name: torch.from_numpy(array) for name, array in state.items()}
    torch.save(tensors, hub.folder / "pytorch_model.bin")
    with pytest.warns(UserWarning, match="needs a safetensors checkpoint"):
        check(Toy.from_weights("hf:org/toy", ready_file=True), state)


def test_cache_converted_is_accepted_and_ignored(hub, state):
    write_safetensors(hub.folder / "model.safetensors", state)
    with pytest.warns(DeprecationWarning, match="has no effect"):
        check(Toy.from_weights("hf:org/toy", cache_converted=True), state)


def test_no_weights(hub):
    with pytest.raises(FileNotFoundError, match="No supported weights file"):
        Toy.from_weights("hf:org/toy")


# A loaded model must be the model that its constructor makes.

# TF CPU segfaults in tf.matmul for large SAM models (known TF bug).
SKIP_TF_CPU = {"SAMModel", "SAMPromptableSegment", "SAM2PromptableSegment"}


def outputs(model, x):
    with inference_scope():
        flat = keras.tree.flatten(model(x))
    return [ops.convert_to_numpy(ops.cast(y, "float32")) for y in flat if y is not None]


@pytest.mark.parametrize("model_name", list(MODEL_TEST_CONFIGS))
def test_every_model_can_be_filled(model_name, tmp_path, monkeypatch):
    """Save the weights of a model, load them into a skeleton of it, and compare. On
    JAX and TensorFlow do it again with a ready file."""
    monkeypatch.setattr(ready, "folder", lambda: tmp_path)
    config = MODEL_TEST_CONFIGS[model_name]
    model = get_cached_model(config)
    forward = keras.backend.backend() != "tensorflow" or model_name not in SKIP_TF_CPU
    if forward:  # first, because the layers of a packed model are built by it
        x = create_test_input(config, model=model)
        want = outputs(model, x)
    state = {f"{i:05}": ops.convert_to_numpy(w) for i, w in enumerate(model.weights)}
    path = write_safetensors(tmp_path / "model.safetensors", state)

    def convert(skeleton, checkpoint):
        assert len(skeleton.weights) == len(checkpoint)
        for w, name in zip(skeleton.weights, checkpoint):
            w.assign(checkpoint[name])

    for ready_file in (False, True)[: 1 if keras.backend.backend() == "torch" else 2]:
        with warnings.catch_warnings():
            # What zeroload says when Keras computes for real.
            warnings.filterwarnings("error", "Keras cannot work out")
            loaded = build_and_load(
                lambda: instantiate_model(config),
                convert,
                Checkpoint(path),
                ready=ready_file,
            )
        assert bool(list(tmp_path.glob("*.weights"))) == ready_file
        # A layer may stay unbuilt only when the model does not use it, such as the last
        # norm of the text encoder of Qwen-Image-2.1.
        assert unbuilt(loaded) == unbuilt(model)

        for name, w in zip(state, loaded.weights, strict=True):
            got = ops.convert_to_numpy(w)
            assert got.dtype == state[name].dtype, w.path
            np.testing.assert_array_equal(got, state[name], err_msg=w.path)
        if forward:
            for a, b in zip(outputs(loaded, x), want, strict=True):
                np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)
