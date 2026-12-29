"""Converted models that stay on disk (JAX and TensorFlow)."""

import hashlib
import os
import subprocess
import sys
from collections import namedtuple

import ml_dtypes
import numpy as np
import pytest

keras = pytest.importorskip("keras")
if keras.backend.backend() not in ("jax", "tensorflow"):
    pytest.skip("only JAX and TensorFlow need such a file", allow_module_level=True)

from keras import ops  # noqa: E402

from tests.zeroload.conftest import write_safetensors  # noqa: E402
from zeromodels.conversion.zeroload import (  # noqa: E402
    Checkpoint,
    SourceFile,
    ready,
)
from zeromodels.conversion.zeroload import keras_weights as zk  # noqa: E402
from zeromodels.conversion.zeroload.skeleton import skeleton  # noqa: E402
from zeromodels.conversion.zeroload.staging import ALIGNMENT, Staging  # noqa: E402

WIDE = 64  # its kernels are large enough to be shared


def address(tensor):
    """Where the data of a tensor or a variable on the CPU is."""
    if keras.backend.backend() == "jax":
        return tensor.unsafe_buffer_pointer()
    import tensorflow as tf

    if isinstance(tensor, tf.Variable):
        tensor = tensor.read_value()
    if tensor.dtype == tf.bfloat16:
        tensor = tf.bitcast(tensor, tf.uint16)
    return np.asarray(memoryview(tensor)).ctypes.data


def on_cpu():
    if keras.backend.backend() == "jax":
        import jax

        return jax.default_backend() == "cpu"
    import tensorflow as tf

    return not tf.config.list_physical_devices("GPU")


needs_cpu = pytest.mark.skipif(not on_cpu(), reason="needs a CPU model")


def build():
    inputs = keras.Input((WIDE,))
    x = keras.layers.Dense(2 * WIDE, name="a")(inputs)
    x = keras.layers.BatchNormalization(name="norm")(x)
    return keras.Model(inputs, keras.layers.Dense(WIDE, name="b")(x))


def convert(model, state):
    for name in "ab":
        layer = model.get_layer(name)
        layer.kernel.assign(state[f"{name}.weight"].T)
        layer.bias.assign(state[f"{name}.bias"])


@pytest.fixture
def state(rng):
    shapes = {
        "a.weight": (2 * WIDE, WIDE),
        "b.weight": (WIDE, 2 * WIDE),
        "a.bias": (2 * WIDE,),
        "b.bias": (WIDE,),
    }
    return {n: rng.normal(size=s).astype("float32") for n, s in shapes.items()}


@pytest.fixture
def path(state, tmp_path):
    folder = tmp_path / "my model"
    folder.mkdir()
    return write_safetensors(folder / "model.safetensors", state)


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(ready, "folder", lambda: tmp_path / "ready")
    return tmp_path / "ready"


def load(path, dtype="float32", convert=convert, **kwargs):
    with zk.dtype_policy(dtype), skeleton():
        model = build()
    plan = zk.compile_model(model, convert, Checkpoint(path))
    return model, zk.load_weights(model, plan, **{"ready": True} | kwargs)


def check(model, state):
    for name in "ab":
        layer = model.get_layer(name)
        dtype = zk.as_dtype(layer.kernel.dtype)
        for variable, value in (
            (layer.kernel, state[f"{name}.weight"].T),
            (layer.bias, state[f"{name}.bias"]),
        ):
            got = ops.convert_to_numpy(variable)
            np.testing.assert_array_equal(got, value.astype(dtype))


def files(folder):
    return sorted(folder.glob("*.weights"))


def content(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def test_the_second_load_reads_nothing(path, state, folder):
    size = sum(array.nbytes for array in state.values())
    model, stats = load(path)
    check(model, state)
    assert stats.bytes_read >= size and stats.bytes_linked == size
    (file,) = files(folder)
    assert file.name.startswith("my--model-")
    assert not list(folder.glob("*.part"))
    made = file.stat().st_mtime_ns

    again, stats = load(path)
    check(again, state)
    assert stats.bytes_read == 0 and stats.bytes_linked == size
    assert files(folder) == [file] and file.stat().st_mtime_ns == made
    x = np.ones((2, WIDE), "float32")
    np.testing.assert_array_equal(
        ops.convert_to_numpy(model(x)), ops.convert_to_numpy(again(x))
    )


@needs_cpu
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_variables_use_the_file(path, state, dtype, monkeypatch):
    maps = []
    memmap = np.memmap

    def remember(*args, **kwargs):
        maps.append(memmap(*args, **kwargs))
        return maps[-1]

    monkeypatch.setattr(np, "memmap", remember)
    state = {n: a.astype(zk.as_dtype(dtype)) for n, a in state.items()}
    model, _ = load(path, dtype)
    check(model, state)
    start = maps[-1].ctypes.data
    for name in "ab":
        at = address(model.get_layer(name).kernel._value)
        assert start <= at < start + maps[-1].size


def test_changes_stay_in_memory(path, state, folder, rng):
    load(path)
    (file,) = files(folder)
    before = content(file)
    model, _ = load(path)
    model.compile(keras.optimizers.SGD(0.1), "mse")
    x = rng.normal(size=(4, WIDE)).astype("float32")
    model.fit(x, x, epochs=3, verbose=0)
    kernel = model.get_layer("a").kernel
    assert (ops.convert_to_numpy(kernel) != state["a.weight"].T).any()
    kernel.assign(np.zeros(kernel.shape, "float32"))
    model.get_layer("b").kernel.assign_add(np.ones((2 * WIDE, WIDE), "float32"))
    assert content(file) == before
    check(load(path)[0], state)


def test_what_changes_the_weights_changes_the_file(path, state, folder):
    load(path)
    load(path, "float16")
    assert len(files(folder)) == 2

    def corrected(model, state):
        convert(model, state)
        model.get_layer("a").kernel.assign(state["a.weight"].T * 2)

    model, _ = load(path, convert=corrected)
    assert len(files(folder)) == 3
    kernel = ops.convert_to_numpy(model.get_layer("a").kernel)
    np.testing.assert_array_equal(kernel, state["a.weight"].T * 2)

    state = {name: array + 1 for name, array in state.items()}
    write_safetensors(path, state)
    os.utime(path, ns=(1, 1))
    check(load(path)[0], state)
    assert len(files(folder)) == 4


def test_the_same_commit_is_the_same_file():
    commit, name = "0123456789" * 4, "sub/model.safetensors"
    uris = [
        f"hf://org/repo@{commit}/{name}",
        f"/a/models--org--repo/snapshots/{commit}/{name}",
        f"C:\\b\\models--org--repo\\snapshots\\{commit}\\{name}".replace("/", "\\"),
    ]
    found = {ready._identity(SourceFile(uri, 5, uri)) for uri in uris}
    assert found == {(commit, name, 5)}
    assert {ready._label(uri) for uri in uris} == {"org--repo"}
    local = [SourceFile("/a/model.safetensors", 5, f"mtime:{n}") for n in (1, 2)]
    assert ready._identity(local[0]) != ready._identity(local[1])


def test_an_unfinished_file_is_not_used(path, state, folder):
    def interrupt(placed, total):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        load(path, progress=interrupt)
    assert not files(folder) and not list(folder.glob("*.part"))

    load(path)
    (file,) = files(folder)
    file.write_bytes(file.read_bytes()[:-1])  # damaged later
    check(load(path)[0], state)
    assert file.stat().st_size % ready.ALIGNMENT == 0


def test_too_small_a_disk(path, folder, monkeypatch):
    usage = namedtuple("usage", "total used free")(10, 0, 10)
    monkeypatch.setattr(ready.shutil, "disk_usage", lambda path: usage)
    with pytest.raises(OSError, match="does not fit"):
        load(path)
    assert not files(folder)


@needs_cpu
def test_it_works_without_asking(path, state, folder, monkeypatch, capsys):
    model, stats = load(path, ready=None)  # a very small model
    check(model, state)
    assert not folder.exists() and stats.bytes_linked == 0

    monkeypatch.setattr(ready, "MINIMUM", 0)
    model, stats = load(path, ready=False)
    assert not folder.exists() and stats.bytes_linked == 0
    capsys.readouterr()
    for made in (True, False):
        model, stats = load(path, ready=None)
        check(model, state)
        assert (stats.bytes_read > 0) == made and stats.bytes_linked > 0
        assert ("ready_file=False" in capsys.readouterr().out) == made
    assert len(files(folder)) == 1


def test_no_file_where_it_is_not_welcome(path, state, folder, monkeypatch):
    monkeypatch.setattr(ready, "MINIMUM", 0)
    size = sum(array.nbytes for array in state.values())
    with monkeypatch.context() as patch:
        patch.setattr(ready, "_is_on_cpu", lambda: False)
        check(load(path, ready=None)[0], state)
    usage = namedtuple("usage", "total used free")
    with monkeypatch.context() as patch:
        patch.setattr(ready.shutil, "disk_usage", lambda _: usage(0, 0, 1.5 * size))
        check(load(path, ready=None)[0], state)
    assert not folder.exists()
    assert ready._is_welcome([SourceFile("/a/b", size)], size)
    assert not ready._is_welcome([SourceFile("hf://o/r@main/b", size)], size)


@needs_cpu
def test_a_load_goes_on_without_the_file(path, state, tmp_path, monkeypatch):
    """Nobody asked for the file, so a folder that cannot be used is no error."""
    monkeypatch.setattr(ready, "MINIMUM", 0)
    (tmp_path / "a file").write_text("")
    monkeypatch.setattr(ready, "folder", lambda: tmp_path / "a file" / "ready")
    with pytest.warns(UserWarning, match="could not be kept on disk"):
        model, stats = load(path, ready=None)
    check(model, state)
    assert stats.bytes_linked == 0
    with pytest.raises(OSError):
        load(path)


def test_progress_reaches_the_end(path):
    for _ in range(2):  # with and without making the file
        seen = []
        load(path, progress=lambda placed, total: seen.append((placed, total)))
        assert seen[-1][0] == seen[-1][1]
        assert [n for n, _ in seen] == sorted(n for n, _ in seen)


@needs_cpu
@pytest.mark.parametrize(
    "dtype",
    ["float32", "float16", ml_dtypes.bfloat16, "int8", "uint8", "int32", "bool"],
)
def test_an_aligned_array_is_not_copied(dtype, rng):
    values = rng.integers(0, 100, size=(64, 128)).astype(dtype)
    name = np.dtype(dtype).name
    variable = keras.Variable(
        keras.initializers.Zeros(), shape=values.shape, dtype=name, trainable=False
    )
    array = Staging(0).empty(values.shape, dtype)
    assert array.ctypes.data % ALIGNMENT == 0
    array[...] = values
    tensor = ready.share(variable, array)
    assert keras.backend.standardize_dtype(tensor.dtype) == name
    np.testing.assert_array_equal(ops.convert_to_numpy(tensor), values)
    assert address(tensor) == array.ctypes.data

    moved = np.empty(values.nbytes + 128, "uint8")
    start = -moved.ctypes.data % 64 + 16
    moved = moved[start : start + values.nbytes].view(dtype).reshape(values.shape)
    moved[...] = values
    tensor = ready.share(variable, moved)  # copied; TensorFlow would crash without it
    np.testing.assert_array_equal(ops.convert_to_numpy(tensor), values)


def test_a_converter_does_not_import_torch():
    """That takes seconds, which JAX and TensorFlow have no use for."""
    code = """
import sys, keras, numpy as np
from zeromodels.conversion.weight_transfer_util import transfer_weights
kernel = keras.Variable(np.zeros((2, 3), "float32"))
transfer_weights("dense/kernel", kernel, np.ones((3, 2), "float32"))
assert keras.ops.convert_to_numpy(kernel).all()
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)
