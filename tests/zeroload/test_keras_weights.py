import os
import warnings

import keras
import numpy as np
import pytest

from tests.zeroload.conftest import write_safetensors
from zeromodels.conversion.zeroload import Checkpoint, Plan
from zeromodels.conversion.zeroload import keras_weights as zk
from zeromodels.conversion.zeroload.loader import build_and_load
from zeromodels.conversion.zeroload.skeleton import skeleton


class Fused(keras.layers.Layer):
    """Hides its sub-layer from shape inference, as some models do."""

    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.inner = keras.layers.Dense(units, name="inner")

    def build(self, input_shape):
        self.bank = self.add_weight(name="bank", shape=(3, self.units, input_shape[-1]))
        self.table = self.add_weight(
            name="table", shape=(4,), trainable=False, initializer="ones"
        )

    def call(self, x):
        pad = keras.ops.full((1, self.units), 0.5, dtype=x.dtype)
        x = self.inner(keras.ops.repeat(x, 2, axis=0))
        return x + pad + keras.ops.sum(self.bank)

    def compute_output_spec(self, x):
        return keras.KerasTensor((x.shape[0], self.units), x.dtype)


def build(dummy_call=True, width=32):
    inputs = keras.Input((width,), name="x")
    outputs = Fused(width, name="fused")(inputs)
    model = keras.Model(inputs, outputs)
    if dummy_call:
        model(keras.ops.zeros((1, width)))
    return model


def tensors(rng, width=32):
    def make(*shape):
        return rng.normal(size=shape).astype("float32")

    out = {"inner.weight": make(width, width), "inner.bias": make(width)}
    for e in range(3):
        out[f"experts.{e}.weight"] = make(width, width)
    return out


def moves(model, state):
    """A converter that only moves values, by filling an array part by part."""
    width = state["inner.bias"].shape[0]
    bank = np.empty((3, width, width), "float32")
    for e in range(3):
        bank[e, : width // 2] = state[f"experts.{e}.weight"][: width // 2]
        bank[e, width // 2 :] = state[f"experts.{e}.weight"][width // 2 :]
    assign(model, state, bank)


def computes(model, state):
    """One that needs the values: it orders the rows of every expert by size."""
    bank = np.stack([state[f"experts.{e}.weight"] for e in range(3)])
    order = np.argsort(np.abs(bank).sum(-1), axis=-1)
    assign(model, state, np.take_along_axis(np.asarray(bank), order[..., None], axis=1))


def assign(model, state, bank):
    for variable in model.weights:
        name = variable.path.rpartition("/")[2]
        if name == "bank":
            variable.assign(bank)
        elif name == "kernel":
            variable.assign(np.transpose(state["inner.weight"]))
        elif name == "bias":
            variable.assign(state["inner.bias"])


def values(model):
    return {
        name: keras.ops.convert_to_numpy(v)
        for name, v in zk.named_weights(model).items()
    }


def expected(convert, state):
    model = build()
    convert(model, state)
    return values(model)


def check(model, want):
    got = values(model)
    assert got.keys() == want.keys()
    for name in want:
        np.testing.assert_array_equal(got[name], want[name], err_msg=name)


@pytest.fixture
def checkpoint(tmp_path, rng):
    state = tensors(rng)
    return Checkpoint(write_safetensors(tmp_path / "model.safetensors", state)), state


def test_skeleton_has_every_weight_and_no_memory():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing may fall back to computing
        with skeleton():
            model = build()
    real = build()
    assert zk.named_weights(model).keys() == zk.named_weights(real).keys()
    assert [w.shape for w in model.weights] == [w.shape for w in real.weights]
    assert all(w._value is None for w in model.weights)


def test_paths_do_not_depend_on_earlier_models():
    def names():
        with skeleton():
            model = keras.Sequential([keras.Input((4,)), keras.layers.Dense(4)])
        return list(zk.named_weights(model))

    assert names() == names()


@pytest.mark.parametrize("canvas", [1, 1 << 30])
def test_converter_that_moves(checkpoint, tmp_path, monkeypatch, canvas):
    monkeypatch.setattr("zeromodels.conversion.zeroload.trace.CANVAS", canvas)
    source, state = checkpoint
    with skeleton():
        model = build()
    plan = zk.compile_model(model, moves, source)
    # A small array is an ordinary one, so its content ends up in the plan.
    assert plan.constants == ([] if canvas == 1 else ["fused/bank"])
    plan.save(tmp_path / "m.zmap")
    zk.load_weights(model, Plan.open(tmp_path / "m.zmap"))
    check(model, expected(moves, state))


def test_converter_that_computes(checkpoint, tmp_path, monkeypatch):
    source, state = checkpoint
    want = expected(computes, state)

    def unfilled():
        with skeleton():
            return build()

    # Small results are stored in the plan.
    model = unfilled()
    plan = zk.compile_model(model, computes, source)
    assert plan.constants == ["fused/bank"] and not plan.computed
    zk.load_weights(model, plan)
    check(model, want)

    # Large ones are computed again by the converter.
    monkeypatch.setattr(zk, "KEEP", 100)
    model = unfilled()
    with pytest.warns(UserWarning, match="computed by the converter"):
        plan = zk.compile_model(model, computes, source)
    assert plan.computed == ["fused/bank"] and not plan.constants
    plan.save(tmp_path / "m.zmap")
    assert os.path.getsize(tmp_path / "m.zmap") < 10_000
    plan = Plan.open(tmp_path / "m.zmap")
    with pytest.raises(ValueError, match="pass `convert`"):
        zk.load_weights(model, plan)
    zk.load_weights(model, plan, computes)
    check(model, want)

    # Loading directly puts them in place at once.
    model = unfilled()
    plan = zk.compile_model(model, computes, source, fill=True)
    assert not plan.computed and "fused/bank" not in plan
    zk.load_weights(model, plan)
    check(model, want)


def test_unused_part_of_the_checkpoint_is_reported(checkpoint):
    source, _ = checkpoint
    with skeleton():
        model = build()
    with pytest.warns(UserWarning, match="is not used by the model: experts.0.weight"):
        zk.compile_model(
            model, lambda m, s: assign(m, s, np.zeros((3, 32, 32), "float32")), source
        )


def test_wrong_shape_and_wrong_model(checkpoint):
    source, _ = checkpoint
    with skeleton():
        model, other = build(), build(width=16)
    with pytest.raises(ValueError, match="Cannot assign"):
        zk.compile_model(
            model, lambda m, s: m.weights[0].assign(s["inner.bias"][:3]), source
        )
    plan = zk.compile_model(model, moves, source)
    with pytest.raises(ValueError, match="the model has"):
        zk.load_weights(other, plan)


class Ids(keras.layers.Layer):
    """Computes values while it is built."""

    def build(self, input_shape):
        self.ids = self.add_weight(
            name="ids", shape=(6,), initializer="zeros", dtype="int32", trainable=False
        )
        self.ids.assign(keras.ops.arange(6, dtype="int32") * 2)

    def call(self, x):
        return x + keras.ops.cast(keras.ops.sum(self.ids), x.dtype)


class Grid(Ids):
    """Also computes a padding while it is called. JAX can only do that on real
    tensors, not in a functional model."""

    def call(self, x, sizes):
        blocks = keras.ops.cast(keras.ops.ceil(x.shape[1] / 4), "int32")
        x = keras.ops.pad(x, [[0, 0], [0, blocks * 4 - x.shape[1]], [0, 0]])
        return x + keras.ops.cast(keras.ops.sum(self.ids) + sizes[0], x.dtype)


class Tower(keras.Model):
    """Creates its weights in a dummy call on numpy arrays of several kinds."""

    def __init__(self):
        super().__init__()
        self.grid, self.dense = Grid(name="grid"), keras.layers.Dense(3, name="dense")

    def call(self, inputs):
        return self.dense(self.grid(inputs["x"], inputs["sizes"]))

    def build_for_transfer(self):
        self({"x": np.zeros((1, 6, 2), "float32"), "sizes": np.array([1, 2], "int32")})


def test_a_model_that_is_built_by_a_dummy_call():
    x = {"x": np.ones((1, 6, 2), "float32"), "sizes": np.array([5, 6], "int32")}
    real = Tower()
    real(x)
    state = {
        w.path.partition("/")[2]: keras.ops.convert_to_numpy(w) for w in real.weights
    }

    def convert(model, state):
        for w in model.dense.weights:
            w.assign(state[w.path.partition("/")[2]])

    with warnings.catch_warnings():
        warnings.filterwarnings("error", "Keras cannot work out|.* were not built")
        model = build_and_load(Tower, convert, state)
    assert len(model.weights) == len(real.weights) == 3
    np.testing.assert_array_equal(
        keras.ops.convert_to_numpy(model(x)), keras.ops.convert_to_numpy(real(x))
    )


def test_a_value_assigned_while_building_is_kept():
    def build():
        inputs = keras.Input((6, 2))
        return keras.Model(inputs, Ids(name="grid")(inputs))

    model = build_and_load(build, lambda model, state: None, {})
    ids = keras.ops.convert_to_numpy(model.get_layer("grid").ids)
    np.testing.assert_array_equal(ids, np.arange(6) * 2)


def test_a_model_without_weights_is_refused():
    with pytest.raises(NotImplementedError, match="`build_for_transfer`"):
        build_and_load(lambda: _NoWeights(), lambda model, state: None, {})


class _NoWeights(keras.Model):
    def call(self, x):
        return x
