"""The RAM of a weight that has arrived on the GPU is used for the next one."""

import gc
import threading

import ml_dtypes
import numpy as np
import pytest

keras = pytest.importorskip("keras")

from tests.zeroload.conftest import write_safetensors  # noqa: E402
from zeromodels.conversion.zeroload import (  # noqa: E402
    Checkpoint,
    engine,
    ready,
    staging,
)
from zeromodels.conversion.zeroload import keras_weights as zk  # noqa: E402
from zeromodels.conversion.zeroload.skeleton import (  # noqa: E402
    skeleton,
    torch_backend,
)
from zeromodels.conversion.zeroload.staging import ALIGNMENT, Staging  # noqa: E402

BACKEND = keras.backend.backend()
MB = 1 << 20


def place(array):
    return array.ctypes.data


def on_a_gpu():
    if BACKEND == "torch":
        return str(torch_backend("core").get_device()) != "cpu"
    return not ready._is_on_cpu()


@pytest.mark.parametrize("dtype", ["float32", ml_dtypes.bfloat16, "bool"])
@pytest.mark.parametrize("shape", [(), (0, 3), (5,), (1024, 1024), (3, 700, 900)])
def test_arrays(shape, dtype):
    pool = Staging(64 * MB)
    for _ in range(3):
        array = pool.empty(shape, dtype)
        assert array.shape == shape and array.dtype == np.dtype(dtype)
        assert not array.size or place(array) % ALIGNMENT == 0
        assert array.flags.c_contiguous
        array[...] = 1
        assert (array == 1).all()


def test_memory_is_used_again():
    pool = Staging(64 * MB)
    array = pool.empty((4, MB), "uint8")
    first = place(array)
    del array
    array = pool.empty((MB, 2), "uint16")  # as large, but of another kind
    assert place(array) == first and pool.held == 4 * MB + ALIGNMENT
    other = pool.empty((4, MB), "uint8")  # the first is in use
    assert abs(place(other) - first) >= 4 * MB


@pytest.mark.parametrize(
    "use",
    [
        lambda array: array[1:, ::2],
        lambda array: array.view("int16").reshape(-1),
        lambda array: memoryview(array),
        lambda array: [array.T[5]],
    ],
)
def test_memory_in_use_is_left_alone(use):
    pool = Staging(64 * MB)
    array = pool.empty((4, MB), "uint8")
    first, user = place(array), use(array)
    del array
    gc.collect()
    assert not pool.free
    other = pool.empty((4, MB), "uint8")
    assert place(other) != first
    del user
    assert place(pool.empty((4, MB), "uint8")) == first


def test_only_memory_of_about_the_same_size():
    pool = Staging(64 * MB)
    large, small = pool.empty(10 * MB, "uint8"), pool.empty(3 * MB, "uint8")
    places = place(large), place(small)
    del large, small
    a = pool.empty(2 * MB, "uint8")
    b = pool.empty(2 * MB, "uint8")
    c = pool.empty(6 * MB, "uint8")
    assert (place(a), place(c)) == places[::-1] and place(b) not in places


def test_it_does_not_keep_more_than_the_limit():
    pool = Staging(20 * MB)
    for size in (8, 9, 3, 1, 19, 2, 5, 11):
        array = pool.empty(size * MB, "uint8")
        del array
        assert pool.held <= 20 * MB
        assert pool.held == sum(memory.nbytes for memory in pool.free)
    arrays = [pool.empty(15 * MB, "uint8") for _ in range(3)]  # all needed at once
    assert pool.held == 3 * (15 * MB + ALIGNMENT)
    del arrays
    pool.close()
    assert not pool.free


@pytest.mark.parametrize("pin", [False, True])
def test_memory_is_not_given_back_all_the_time(pin, monkeypatch):
    """Arrays in use that fill the limit leave no room for what the sizes are rounded
    up to. Every free block was dropped then, and pinned again for the next array."""
    taken = []

    def take(size):
        taken.append(size)
        return staging._plain(size)

    monkeypatch.setattr(Staging, "_pinned", lambda self, size: take(size))
    pool = Staging(24 * MB, pin)
    arrays, sizes = [], [3 * MB, 5 * MB, 3 * MB, 6 * MB, 3 * MB]
    for i in range(200):
        size = sizes[i % 5]
        while sum(array.nbytes for array in arrays) + size > 24 * MB:
            del arrays[0]
        arrays.append(pool.empty(size, "uint8"))
        assert pool.held <= 24 * MB * (2 if pin else 1) + 5 * ALIGNMENT
    assert len(taken) <= 12 if pin else not taken


def test_arrays_that_end_in_other_threads():
    """As those do that JAX copies in the background."""
    pool = Staging(512 * MB)

    def use(arrays):
        while arrays:
            array = arrays.pop()
            value = array[0]
            assert (array == value).all()

    threads = []
    for number in range(8):
        arrays = [pool.empty(MB + number, "uint8") for _ in range(10)]
        for i, array in enumerate(arrays):
            array[...] = i
        del array
        threads.append(threading.Thread(target=use, args=(arrays,)))
        threads[-1].start()
        del arrays
    for thread in threads:
        thread.join()
    assert len(pool.free) == len({id(memory) for memory in pool.free})
    assert pool.held == sum(memory.nbytes for memory in pool.free)


def model_and_plan(tmp_path, rng, dtype="float32", layers=6):
    """Dense layers of different sizes, whose weights are turned."""
    widths = [64 + 32 * (i % 3) for i in range(layers + 1)]
    state = {
        str(i): rng.normal(size=(widths[i + 1], widths[i])).astype("float32")
        for i in range(layers)
    }
    path = write_safetensors(tmp_path / "model.safetensors", state)
    with zk.dtype_policy(dtype), skeleton():
        x = inputs = keras.Input((widths[0],))
        for i in range(layers):
            x = keras.layers.Dense(widths[i + 1], use_bias=False, name=f"d{i}")(x)
        model = keras.Model(inputs, x)

    def convert(model, state):
        for i in range(layers):
            model.get_layer(f"d{i}").kernel.assign(state[str(i)].T)

    plan = zk.compile_model(model, convert, Checkpoint(path))
    kind = ml_dtypes.bfloat16 if dtype == "bfloat16" else dtype
    return model, plan, [state[str(i)].T.astype(kind) for i in range(layers)]


@pytest.fixture
def pools(monkeypatch):
    """Every pool that is made, with small arrays in them too, and small requests, so
    that the weights come one after the other."""
    made, init = [], Staging.__init__

    def recorded(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.blocks, take = 0, self._take

        def counted(size):
            before = self.held
            memory = take(size)
            self.blocks += self.held != before
            return memory

        self._take = counted
        made.append(self)

    monkeypatch.setattr(Staging, "__init__", recorded)
    monkeypatch.setattr(staging, "SMALL", 1024)
    monkeypatch.setattr(engine, "TILE", 4096)
    monkeypatch.setattr(engine, "TASK", 16384)
    monkeypatch.setattr(zk, "_sink", zk._VariableSink)  # what a GPU model uses
    return made


def check(model, want):
    for weight, values in zip(model.weights, want, strict=True):
        got = keras.ops.convert_to_numpy(weight)
        np.testing.assert_array_equal(got, values.astype(got.dtype))


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_a_model_that_copies(dtype, tmp_path, rng, monkeypatch, pools):
    """As on a GPU: nobody uses the memory after the copy."""
    real = zk.share
    if not on_a_gpu():
        monkeypatch.setattr(zk, "share", lambda v, array: real(v, array.copy()))
    model, plan, want = model_and_plan(tmp_path, rng, dtype, layers=24)
    zk.load_weights(model, plan, link=False, memory=100_000, workers=2)
    check(model, want)
    assert pools[-1].blocks < len(want) / 2


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_a_model_that_uses_the_memory(dtype, tmp_path, rng, pools):
    """As on a CPU. No weight may end up in the memory of another."""
    model, plan, want = model_and_plan(tmp_path, rng, dtype, layers=24)
    zk.load_weights(model, plan, link=False, memory=100_000, workers=2)
    gc.collect()
    check(model, want)
    if not on_a_gpu():
        assert pools[-1].blocks == len(want)


def test_the_memory_limit_is_that_of_the_load(tmp_path, rng, pools):
    model, plan, _ = model_and_plan(tmp_path, rng)
    zk.load_weights(model, plan, link=False, memory=12345)
    copying = zk.SENDING if BACKEND == "jax" else 0  # in the background
    assert pools[-1].limit == 12345 + copying and not pools[-1].free


def test_small_models_and_other_devices_do_not_pin(monkeypatch):
    assert not zk._VariableSink({}, staging.PIN_FROM - 1).staging.pin
    large = zk._VariableSink({}, staging.PIN_FROM).staging
    assert large.pin == zk._is_on_cuda()


@pytest.mark.skipif(BACKEND != "torch", reason="only torch pins")
def test_memory_that_cannot_be_pinned(monkeypatch):
    import torch

    def refuse(*args, **kwargs):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(torch, "empty", refuse)
    pool = Staging(64 * MB, pin=True)
    array = pool.empty((3, MB), "uint8")
    array[...] = 7
    assert not pool.pin and place(array) % ALIGNMENT == 0
    del array
    pool.empty((3, MB), "uint8")
    pool.close()


@pytest.mark.skipif(not zk._is_on_cuda(), reason="needs CUDA")
def test_pinned_memory(tmp_path, rng, monkeypatch, pools):
    import torch

    pool = Staging(64 * MB, pin=True)
    array = pool.empty((4, MB), "uint8")
    assert torch.from_numpy(array).is_pinned() and pool.held == 4 * MB
    first = place(array)
    del array
    assert place(pool.empty((3, MB), "uint8")) == first
    pool.close()

    monkeypatch.setattr(zk, "PIN_FROM", 0)
    model, plan, want = model_and_plan(tmp_path, rng, "bfloat16", layers=24)
    zk.load_weights(model, plan, memory=100_000)
    check(model, want)
    assert pools[-1].pinned and pools[-1].blocks < len(want) / 2


@pytest.mark.skipif(BACKEND != "jax", reason="only JAX copies in the background")
def test_jax_does_not_get_far_behind(tmp_path, rng, monkeypatch, pools):
    monkeypatch.setattr(zk, "SENDING", 30_000)
    model, plan, want = model_and_plan(tmp_path, rng, layers=24)
    seen, limit = [], zk._VariableSink._limit

    def recorded(self, value, size):
        limit(self, value, size)
        assert self.sending == sum(size for _, size in self.sent)
        seen.append(self.sending)

    monkeypatch.setattr(zk._VariableSink, "_limit", recorded)
    zk.load_weights(model, plan, link=False)
    check(model, want)
    assert len(seen) == len(want) and max(seen) <= 30_000
