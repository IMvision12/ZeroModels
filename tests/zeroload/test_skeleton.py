"""Building models of which nothing may be computed for real."""

import warnings

import numpy as np
import pytest

keras = pytest.importorskip("keras")
if keras.backend.backend() != "torch":
    pytest.skip("these are workarounds for torch", allow_module_level=True)

import torch  # noqa: E402
from keras import ops  # noqa: E402

from zeromodels.conversion.zeroload.skeleton import (  # noqa: E402
    SMALL,
    build_all,
    skeleton,
)

WIDE = 1 << 24  # a Dense layer of this size squared would need 10^15 bytes


class Splits(keras.layers.Layer):
    """Asks a tensor for values, like the vision parts of Qwen2-VL and Kimi."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.dense = keras.layers.Dense(WIDE)

    def call(self, x, grid):
        height, width = (int(n) for n in ops.convert_to_numpy(grid)[0])
        sizes = (ops.convert_to_tensor([height, width]) * 2).tolist()
        assert sizes == [4, 6]
        x = self.dense(x)
        return ops.reshape(x[:, : height * width], (-1, height, width, WIDE))


class Declares(keras.layers.Layer):
    """Cannot be traced, but says what comes out."""

    def build(self, shape):
        self.kernel = self.add_weight(name="kernel", shape=(shape[-1], WIDE))

    def call(self, x):
        if float(ops.sum(x)) > 0:
            return ops.matmul(x, self.kernel)
        return ops.matmul(x, self.kernel) * 2

    def compute_output_spec(self, x):
        return keras.KerasTensor((*x.shape[:-1], WIDE), x.dtype)


@pytest.fixture(autouse=True)
def nothing_is_computed(monkeypatch):
    """A warning is what zeroload gives when Keras starts to compute for real."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", DeprecationWarning)
        yield


def test_small_tensors_keep_their_values():
    with skeleton():
        layer = Splits()
        out = layer(ops.zeros((1, 8, WIDE)), ops.convert_to_tensor([[2, 3]], "int32"))
    assert tuple(out.shape) == (1, 2, 3, WIDE)
    assert tuple(layer.dense.kernel.shape) == (WIDE, WIDE)
    assert all(v._value is None for v in layer.weights)


def test_layer_that_needs_values_declares_its_output():
    with skeleton():
        inner, outer = Declares(), keras.layers.Dense(4)
        model = keras.Sequential([inner, outer])
        out = model(ops.zeros((1, WIDE)))
    assert tuple(out.shape) == (1, 4)
    assert tuple(inner.kernel.shape) == (WIDE, WIDE)
    assert tuple(outer.kernel.shape) == (WIDE, 4)


def test_exchanged_layers_get_built():
    with skeleton():
        inputs = keras.Input((8,))
        model = keras.Model(inputs, keras.layers.Dense(WIDE, name="a")(inputs))
        model.get_layer("a").built  # built with the graph
        extra = keras.layers.Dense(WIDE, name="b")

        original = model.get_layer("a").call
        model.get_layer("a").call = lambda x: extra(original(x))
        assert not extra.built
        build_all(model)
    assert tuple(extra.kernel.shape) == (WIDE, WIDE)


def test_everything_is_put_back():
    call, function = keras.layers.Layer.__call__, torch.Tensor.repeat_interleave
    with skeleton():
        keras.layers.Dense(4)(ops.zeros((1, 4)))
    assert keras.layers.Layer.__call__ is call
    assert torch.Tensor.repeat_interleave is function
    dense = keras.layers.Dense(4)
    out = dense(np.ones((2, 4), "float32"))
    assert out.device.type != "meta" and dense.kernel._value is not None
    with pytest.raises(NotImplementedError):
        torch.zeros(3, device="meta").tolist()


def test_values_are_dropped_when_they_change():
    from zeromodels.conversion.zeroload.skeleton import _small_values_mode

    with _small_values_mode()():
        x = torch.arange(4, device="meta")
        x += 1
        assert x.tolist() == [1, 2, 3, 4]
        x[1] = 9
        assert x.tolist() == [1, 9, 3, 4]
        assert (x[1:] * 2).sum().item() == 32
        x.copy_(
            torch.empty(4, device="meta", dtype=x.dtype)
            + torch.rand(4, device="meta").long()
        )
        with pytest.raises(NotImplementedError):
            x.tolist()
        big = torch.zeros(SMALL + 1, device="meta")
        with pytest.raises(NotImplementedError):
            big.tolist()


def test_unset_memory_is_not_taken_for_values():
    from zeromodels.conversion.zeroload.skeleton import _small_values_mode

    with _small_values_mode()():
        x = torch.empty(3, device="meta", dtype=torch.int32)
        with pytest.raises(NotImplementedError):
            x.tolist()
        assert x.fill_(7).tolist() == [7, 7, 7]
        assert torch.empty_like(x).zero_().tolist() == [0, 0, 0]
        with pytest.raises(NotImplementedError):
            torch.empty_like(x).tolist()
        # Keras moves a tensor to the meta device like this.
        assert torch.empty_like(x, device="meta").tolist() == [7, 7, 7]
        assert torch.empty_like(torch.arange(3), device="meta").tolist() == [0, 1, 2]
        # Keras 3.16 does it like this.
        assert torch.empty_like(x, dtype=None, device="meta").tolist() == [7, 7, 7]
        x = torch.empty_like(x, dtype=torch.float32, device="meta")
        assert x.dtype == torch.float32 and x.tolist() == [7.0, 7.0, 7.0]


def test_values_survive_a_second_conversion():
    """Models convert their inputs again: what they get may be numpy."""

    class Again(keras.layers.Layer):
        def __init__(self):
            super().__init__()
            self.dense = keras.layers.Dense(WIDE)

        def call(self, x, grid):
            grid = ops.convert_to_tensor(ops.convert_to_tensor(grid), "int32")
            side = int(ops.convert_to_numpy(ops.convert_to_tensor(grid))[0])
            return ops.reshape(self.dense(x), (-1, side, side, WIDE))

    with skeleton():
        layer = Again()
        out = layer(ops.zeros((4, 8)), np.array([2], "int64"))
    assert tuple(out.shape) == (1, 2, 2, WIDE)
    assert layer.dense.built


class Grid(keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.dense = keras.layers.Dense(WIDE)

    def call(self, x):
        side = int(ops.convert_to_numpy(ops.full((1,), 2, dtype="int32"))[0])
        return ops.reshape(self.dense(x), (-1, side, side, WIDE))


def test_full_keeps_its_value():
    with skeleton():
        layer = Grid()
        assert tuple(layer(ops.zeros((4, 8))).shape) == (1, 2, 2, WIDE)
    assert layer.dense.built


def test_unbuilt_layers_are_reported():
    from zeromodels.conversion.zeroload.skeleton import check_built

    class Forgets(keras.layers.Layer):
        def __init__(self):
            super().__init__()
            self.lost = keras.layers.Dense(4, name="lost")

        def build(self, shape):
            pass

        def call(self, x):
            return x

    with skeleton():
        inputs = keras.Input((8,))
        model = keras.Model(inputs, Forgets()(inputs))
    with pytest.warns(UserWarning, match="1 layers .* not built.*lost"):
        check_built(model)


def test_a_layer_without_weights_computes_constants():
    with skeleton():
        mask = keras.layers.Reshape((2, 2))(ops.ones((1, 4)))
        inputs = keras.Input((2, 2))
        model = keras.Model(inputs, inputs * mask)
    assert mask.device.type != "meta" and ops.convert_to_numpy(mask).sum() == 4
    assert model.count_params() == 0
