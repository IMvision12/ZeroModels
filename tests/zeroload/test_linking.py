"""Weights that stay in their file (torch with a CPU model)."""

import os

import numpy as np
import pytest

keras = pytest.importorskip("keras")
if keras.backend.backend() != "torch":
    pytest.skip("only torch can use the memory of a file", allow_module_level=True)

import torch  # noqa: E402
from keras import ops  # noqa: E402

from tests.zeroload.conftest import write_safetensors  # noqa: E402
from zeromodels.conversion.zeroload import Checkpoint, SourceChanged  # noqa: E402
from zeromodels.conversion.zeroload import keras_weights as zk  # noqa: E402
from zeromodels.conversion.zeroload.skeleton import skeleton  # noqa: E402

pytestmark = pytest.mark.skipif(
    zk.torch_backend("core").get_device() != "cpu", reason="needs a CPU model"
)


def build():
    inputs = keras.Input((8,))
    x = keras.layers.Dense(6, name="a")(inputs)
    return keras.Model(inputs, keras.layers.Dense(6, name="b")(x))


def assign(a, b):
    """A converter that gives the layers these ``(kernel, bias)`` pairs."""

    def convert(model, state):
        for name, pick in (("a", a), ("b", b)):
            layer = model.get_layer(name)
            for variable, value in zip((layer.kernel, layer.bias), pick(state)):
                variable.assign(value)

    return convert


transposed = assign(
    lambda s: (s["a.weight"].T, s["a.bias"]), lambda s: (s["b.weight"].T, s["b.bias"])
)


@pytest.fixture
def state(rng):
    shapes = {"a.weight": (6, 8), "a.bias": (6,), "b.weight": (6, 6), "b.bias": (6,)}
    return {n: rng.normal(size=s).astype("float32") for n, s in shapes.items()}


@pytest.fixture
def path(state, tmp_path):
    return write_safetensors(tmp_path / "model.safetensors", state)


def load(path, convert=transposed, dtype="float32", **kwargs):
    with zk.dtype_policy(dtype), skeleton():
        model = build()
    plan = zk.compile_model(model, convert, Checkpoint(path))
    return model, zk.load_weights(model, plan, **kwargs)


def linked(model, path):
    """Names of the weights that are in the file."""
    size = os.path.getsize(path)
    weights = zk.named_weights(model).items()
    return [n for n, v in weights if v._value.untyped_storage().nbytes() == size]


def check(model, state, convert=transposed):
    real = build()
    convert(real, state)
    for got, want in zip(model.weights, real.weights, strict=True):
        got, want = ops.convert_to_numpy(got), ops.convert_to_numpy(want)
        np.testing.assert_array_equal(got, want)


def test_weights_stay_in_the_file(path, state):
    model, stats = load(path)
    assert len(linked(model, path)) == 4
    assert stats.bytes_linked == sum(a.nbytes for a in state.values())
    assert stats.bytes_read == 0
    check(model, state)
    x = np.ones((2, 8), "float32")
    copy, stats = load(path, link=False)
    assert not linked(copy, path) and stats.bytes_linked == 0
    np.testing.assert_allclose(
        ops.convert_to_numpy(model(x)), ops.convert_to_numpy(copy(x)), rtol=1e-5
    )


def test_a_write_does_not_reach_the_file(path, state):
    before = open(path, "rb").read()
    model, _ = load(path)
    kernel = model.get_layer("a").kernel
    kernel.assign(ops.zeros(kernel.shape))
    assert open(path, "rb").read() == before
    assert not ops.convert_to_numpy(kernel).any()
    np.testing.assert_array_equal(
        ops.convert_to_numpy(model.get_layer("b").kernel), state["b.weight"].T
    )
    check(load(path)[0], state)  # a second model does not see it either


def test_a_linked_model_can_be_trained(path, state):
    before = open(path, "rb").read()
    model, _ = load(path)
    assert all(p.requires_grad for p in model.parameters())
    model.compile("adam", "mse")
    x, y = np.ones((4, 8), "float32"), np.zeros((4, 6), "float32")
    first = model.evaluate(x, y, verbose=0)
    model.fit(x, y, epochs=5, verbose=0)
    assert model.evaluate(x, y, verbose=0) < first
    assert open(path, "rb").read() == before


def test_two_variables_never_share_memory(path, state):
    same = assign(
        lambda s: (s["a.weight"].T, s["a.bias"]),
        lambda s: (s["b.weight"].T, s["a.bias"]),
    )
    with pytest.warns(UserWarning, match="is not used"):
        model, _ = load(path, same)
    assert linked(model, path) == ["a/kernel", "a/bias", "b/kernel"]
    model.get_layer("a").bias.assign(np.zeros(6))
    np.testing.assert_array_equal(
        ops.convert_to_numpy(model.get_layer("b").bias), state["a.bias"]
    )


@pytest.mark.parametrize("axis", [0, 1])
def test_parts_of_one_tensor(tmp_path, rng, axis):
    """Rows of a tensor lie apart in the file. Columns lie between each other: those
    could be linked too, but it is not checked that they do not overlap."""
    shape = [6, 8]
    shape[axis] = 14
    both = rng.normal(size=shape).astype("float32")
    if axis == 0:  # (14, 8): 8 rows for `a`, 6 for `b`
        both = both[:, :6]
        parts = assign(
            lambda s: (s["both"][:8], s["bias"][0]),
            lambda s: (s["both"][8:], s["bias"][1]),
        )
    else:  # (6, 14)
        parts = assign(
            lambda s: (s["both"][:, :8].T, s["bias"][0]),
            lambda s: (s["both"][:, 8:].T, s["bias"][1]),
        )
    state = {"both": np.ascontiguousarray(both), "bias": np.ones((2, 6), "float32")}
    path = write_safetensors(tmp_path / "m.safetensors", state)
    model, _ = load(path, parts)
    copied = [] if axis == 0 else ["b/kernel"]
    assert [n for n in zk.named_weights(model) if n not in linked(model, path)] == (
        copied
    )
    check(model, state, parts)


def test_what_is_not_plainly_in_the_file_is_copied(path, state):
    changed = assign(
        lambda s: (s["a.weight"][::-1].T, s["a.bias"] * 2),
        lambda s: (np.concatenate([s["b.weight"][3:], s["b.weight"][:3]]), s["b.bias"]),
    )
    model, _ = load(path, changed)
    assert linked(model, path) == ["b/bias"]
    check(model, state, changed)


def test_another_dtype_is_copied(path, state):
    model, stats = load(path, dtype="bfloat16")
    assert not linked(model, path) and stats.bytes_linked == 0
    assert model.weights[0].dtype == "bfloat16"


def test_bfloat16(tmp_path, state):
    bf16 = {n: zk.as_dtype("bfloat16").type(a) for n, a in state.items()}
    path = write_safetensors(tmp_path / "model.safetensors", bf16)
    model, _ = load(path, dtype="bfloat16")
    assert len(linked(model, path)) == 4
    for name in "ab":
        got = model.get_layer(name).kernel.value.detach().float().numpy()
        np.testing.assert_array_equal(got, bf16[f"{name}.weight"].T.astype("float32"))


def test_a_linked_model_can_be_loaded_again(tmp_path, path, state):
    model, _ = load(path)
    other = {name: array + 1 for name, array in state.items()}
    source = Checkpoint(write_safetensors(tmp_path / "other.safetensors", other))
    zk.load_weights(model, zk.compile_model(model, transposed, source))
    check(model, other)
    check(load(path)[0], state)


def test_a_linked_model_can_be_saved(tmp_path, path, state):
    model, _ = load(path)
    model.save_weights(tmp_path / "m.weights.h5")
    copy = build()
    copy.load_weights(tmp_path / "m.weights.h5")
    check(copy, state)
    torch.save(model.state_dict(), tmp_path / "m.pt")
    saved = torch.load(tmp_path / "m.pt", weights_only=True)
    for name, tensor in model.state_dict().items():
        assert torch.equal(saved[name], tensor)


def test_progress_counts_linked_weights(path):
    half = assign(
        lambda s: (s["a.weight"].T, s["a.bias"]),
        lambda s: (s["b.weight"].T * 2, s["b.bias"]),
    )
    calls = []
    with zk.dtype_policy("float32"), skeleton():
        model = build()
    plan = zk.compile_model(model, half, Checkpoint(path))
    total = plan.nbytes
    zk.load_weights(model, plan, progress=lambda *call: calls.append(call))
    assert calls[0] == (total - 6 * 6 * 4, total) and calls[-1] == (total, total)


def test_a_changed_file_is_refused(path, state):
    with skeleton():
        model = build()
    plan = zk.compile_model(model, transposed, Checkpoint(path))
    os.utime(path, (1, 1))
    with pytest.raises(SourceChanged):
        zk.load_weights(model, plan)


def test_a_file_that_cannot_be_mapped_is_copied(path, state, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("not supported")

    monkeypatch.setattr(np, "memmap", fail)
    model, stats = load(path)
    assert stats.bytes_linked == 0
    check(model, state)
