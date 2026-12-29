"""Building layers that are alike without tracing each of them."""

import contextlib

import numpy as np
import pytest

keras = pytest.importorskip("keras")

from keras import layers, ops  # noqa: E402

from zeromodels.conversion.zeroload import keras_weights as zk  # noqa: E402
from zeromodels.conversion.zeroload.repeat import repeated_layers  # noqa: E402
from zeromodels.conversion.zeroload.skeleton import skeleton  # noqa: E402

DIM = 6


class Block(layers.Layer):
    """Creates its weights and sublayers in the usual places. ``calls`` counts how often
    a block is run or traced."""

    calls = 0

    def __init__(self, units=8, scale=None, inner=None, **kwargs):
        super().__init__(**kwargs)
        self.scale = scale
        self.norm = layers.LayerNormalization(name="norm")
        self.up = inner or layers.Dense(units, name="up")

    def build(self, shape):
        self.norm.build(shape)
        self.up.build(shape)
        self.down = layers.Dense(shape[-1], name="down")
        self.down.build((*shape[:-1], self.up.units))
        self.gain = self.add_weight(name="gain", shape=(shape[-1],))

    def call(self, x):
        Block.calls += 1
        y = self.gain * ops.cast(self.down(ops.tanh(self.up(self.norm(x)))), x.dtype)
        return x + y


class Lazy(Block):
    """Has no ``build``: Keras runs it to learn what is inside."""

    build = layers.Layer.build

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.down = layers.Dense(DIM, name="down")

    def call(self, x):
        Block.calls += 1
        return x + self.down(ops.tanh(self.up(self.norm(x))))


class Remembers(Block):
    """Sets something up when it runs."""

    def call(self, x):
        self.width = x.shape[-1]
        return super().call(x) * self.width


class Grows(layers.Layer):
    """What comes out depends on an attribute."""

    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def call(self, x):
        return ops.tile(x, (1, 1, self.units))


def stack(blocks, shape=(4, DIM)):
    x = inputs = keras.Input(shape)
    for block in blocks:
        x = block(x)
    return keras.Model(inputs, layers.Dense(3, name="head")(x))


def built(make):
    """The model of ``make``, built with and without the shortcut, each followed by the
    number of times that a block ran."""
    out = []
    for scope in (skeleton, contextlib.nullcontext):
        keras.utils.clear_session(free_memory=False)
        before = Block.calls
        with scope():
            model = make()
        out += [model, Block.calls - before]
    return out


def check(got, want):
    """``got`` has the same variables as ``want``, and computes the same."""

    def facts(model):
        return [
            (v.path, tuple(v.shape), str(v.dtype), v.trainable) for v in model.variables
        ]

    def outputs(layer):
        tensors = [t for node in layer._inbound_nodes for t in node.output_tensors]
        return [(tuple(t.shape), t.dtype) for t in tensors]

    assert facts(got) == facts(want)
    assert [w.path for w in got.weights] == [w.path for w in want.weights]
    for a, b in zip(got.layers, want.layers, strict=True):
        assert (a.name, a.built) == (b.name, b.built)
        assert outputs(a) == outputs(b)
    values = {f"{i}": ops.convert_to_numpy(w) for i, w in enumerate(want.weights)}

    def convert(model, state):
        for w, value in zip(model.weights, state.values(), strict=True):
            w.assign(value)

    zk.load_weights(got, zk.compile_model(got, convert, values, fill=True))
    x = np.random.default_rng(0).normal(size=(2, 4, DIM)).astype("float32")
    np.testing.assert_allclose(
        ops.convert_to_numpy(got(x)), ops.convert_to_numpy(want(x)), rtol=1e-5
    )


@pytest.mark.parametrize("cls", [Block, Lazy])
def test_only_the_first_is_traced(cls):
    got, traced, want, _ = built(lambda: stack(cls(name=f"b_{i}") for i in range(12)))
    _, alone, _, _ = built(lambda: stack([cls(name="b_0")]))
    assert traced == alone
    check(got, want)


def test_automatic_names_stay_the_same():
    class Unnamed(Block):
        def build(self, shape):
            super().build(shape)
            self.offset = self.add_weight(shape=(shape[-1],))

    got, traced, want, _ = built(lambda: stack(Unnamed() for _ in range(4)))
    _, alone, _, _ = built(lambda: stack([Unnamed()]))
    assert traced == alone
    check(got, want)


def test_blocks_that_differ_are_not_mixed_up():
    def make():
        return stack(
            [
                Block(8, name="a_1"),
                Block(16, name="a_2"),
                Block(inner=layers.Dense(5, name="up"), name="a_3"),
                Block(inner=layers.Dense(7, name="up"), name="a_4"),
                Block(8, dtype="float16", name="a_5"),
                Block(8, trainable=False, name="a_6"),
                Block(8, name="a_7"),
                Block(16, name="a_8"),
            ]
        )

    got, _, want, _ = built(make)
    check(got, want)


def test_the_shape_that_goes_in_counts():
    def make():
        inputs = keras.Input((4, DIM))
        x = Block(name="b_1")(inputs)
        x = Grows(2, name="g_1")(x)
        x = Block(name="b_2")(x)
        x = Grows(3, name="g_2")(x)
        return keras.Model(inputs, Block(name="b_3")(x))

    got, _, want, _ = built(make)
    check(got, want)
    assert got.output_shape[-1] == 6 * DIM


def test_an_object_of_its_own_makes_a_block_different():
    got, traced, want, _ = built(
        lambda: stack(Block(scale=object(), name=f"b_{i}") for i in range(3))
    )
    _, alone, _, _ = built(lambda: stack([Block(name="b_0")]))
    assert traced == 3 * alone
    check(got, want)


def test_what_a_call_sets_up_is_there():
    got, _, want, _ = built(lambda: stack(Remembers(name=f"b_{i}") for i in range(3)))
    assert [layer.width for layer in got.layers[1:-1]] == [DIM] * 3
    check(got, want)


def test_a_layer_that_is_used_twice():
    def make():
        inputs = keras.Input((4, DIM))
        shared, other = Block(name="b_1"), Block(name="b_2")
        x = shared(other(shared(shared(inputs))))
        return keras.Model(inputs, x)

    got, _, want, _ = built(make)
    check(got, want)


def test_sublayers_of_every_kind():
    """Layers in lists and dicts, one of Keras's own with a mask, and dropout."""

    class Holder(layers.Layer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.items = [layers.Dense(DIM, name=f"d_{i}") for i in range(2)]
            self.named = {"drop": layers.Dropout(0.1, name="drop")}
            self.attention = layers.MultiHeadAttention(2, 3, name="attention")

        def build(self, shape):
            for item in self.items:
                item.build(shape)
            self.attention.build(shape, shape)

        def call(self, x, training=False):
            for item in self.items:
                x = item(x)
            return self.attention(self.named["drop"](x, training=training), x)

    got, _, want, _ = built(lambda: stack(Holder(name=f"h_{i}") for i in range(4)))
    check(got, want)
    first, last = got.get_layer("h_0"), got.get_layer("h_3")
    assert first.attention is not last.attention
    seeds = [layer.named["drop"].seed_generator.state for layer in (first, last)]
    assert seeds[0] is not seeds[1]


def test_keras_is_put_back():
    layer_class = layers.Layer
    before = layer_class.__call__, layer_class.compute_output_spec
    with pytest.raises(ZeroDivisionError), repeated_layers():
        assert layer_class.__call__ is not before[0]
        1 / 0
    assert (layer_class.__call__, layer_class.compute_output_spec) == before
