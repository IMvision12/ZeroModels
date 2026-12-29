"""How weights get to torch when they are not written in place, as on a GPU."""

import ml_dtypes
import numpy as np
import pytest

keras = pytest.importorskip("keras")
if keras.backend.backend() != "torch":
    pytest.skip("only for torch", allow_module_level=True)

import torch  # noqa: E402
from keras import ops  # noqa: E402

from tests.zeroload.conftest import write_safetensors  # noqa: E402
from zeromodels.conversion.zeroload import Checkpoint, ready  # noqa: E402
from zeromodels.conversion.zeroload import keras_weights as zk  # noqa: E402
from zeromodels.conversion.zeroload.skeleton import skeleton  # noqa: E402
from zeromodels.conversion.zeroload.staging import Staging  # noqa: E402

DEVICE = torch.device(zk.torch_backend("core").get_device()).type


def variable_of(shape, dtype):
    zeros = keras.initializers.Zeros()
    return keras.Variable(zeros, shape=shape, dtype=dtype, trainable=False)


@pytest.mark.parametrize(
    "dtype",
    ["float32", "float16", ml_dtypes.bfloat16, "int8", "uint8", "int32", "bool"],
)
@pytest.mark.parametrize("shape", [(64, 128), (3,), (), (0, 4)])
def test_values_go_to_the_device_as_they_are(dtype, shape, rng, monkeypatch):
    values = np.asarray(rng.integers(0, 100, size=shape)).astype(dtype)
    name = np.dtype(dtype).name
    variable = variable_of(shape, name)
    array = Staging(0).empty(shape, dtype)
    array[...] = values

    def convert(*args, **kwargs):
        raise AssertionError("Keras copies the array and makes float32 of bfloat16")

    monkeypatch.setattr(variable, "_convert_to_tensor", convert)
    tensor = ready.share(variable, array)
    assert tensor.device.type == DEVICE and tuple(tensor.shape) == shape
    assert keras.backend.standardize_dtype(tensor.dtype) == name
    np.testing.assert_array_equal(ops.convert_to_numpy(tensor), values)
    if DEVICE == "cpu" and array.size:
        assert tensor.data_ptr() == array.ctypes.data


def test_every_bfloat16_value_survives():
    bits = np.arange(1 << 16, dtype="uint16")
    array = bits.view(ml_dtypes.bfloat16)
    tensor = ready.share(variable_of(array.shape, "bfloat16"), array)
    got = tensor.view(torch.int16).cpu().numpy().view("uint16")
    np.testing.assert_array_equal(got, bits)


def test_a_dtype_that_keras_changes(rng):
    values = rng.integers(0, 1 << 32, size=(4, 5), dtype="uint32")
    variable = variable_of(values.shape, "uint32")
    tensor = ready.share(variable, values)
    assert tensor.dtype == variable.value.dtype
    np.testing.assert_array_equal(tensor.cpu().numpy(), values)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_a_model(dtype, rng, tmp_path, monkeypatch):
    kernel = rng.normal(size=(6, 8)).astype("float32")
    path = write_safetensors(tmp_path / "model.safetensors", {"kernel": kernel})
    monkeypatch.setattr(zk, "_sink", zk._VariableSink)  # what a GPU model uses
    with zk.dtype_policy(dtype), skeleton():
        inputs = keras.Input((8,))
        layer = keras.layers.Dense(6, use_bias=False)
        model = keras.Model(inputs, layer(inputs))

    def convert(model, state):
        layer.kernel.assign(state["kernel"].T)

    plan = zk.compile_model(model, convert, Checkpoint(path))
    zk.load_weights(model, plan, link=False)
    assert isinstance(layer.kernel.value, torch.nn.Parameter)
    assert layer.kernel.value.device.type == DEVICE
    want = kernel.T.astype(ml_dtypes.bfloat16 if dtype == "bfloat16" else dtype)
    np.testing.assert_array_equal(ops.convert_to_numpy(layer.kernel), want)
    model(ops.ones((2, 8))).sum().backward()
    assert layer.kernel.value.grad is not None
