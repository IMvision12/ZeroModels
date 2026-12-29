import operator

import numpy as np
import pytest

from tests.zeroload.conftest import same, write_safetensors
from zeromodels.conversion.zeroload import Checkpoint, Plan, TracedArray, tracing
from zeromodels.conversion.zeroload.kernels import DTYPES

BF16 = DTYPES["BF16"]


@pytest.fixture
def state(tmp_path, rng):
    real = {
        "a": rng.standard_normal((6, 8, 10)).astype("float32"),
        "b": rng.standard_normal((6, 8, 10)).astype("float32"),
        "k": rng.standard_normal((12, 20)).astype(BF16),
        "i": np.arange(24, dtype="int64").reshape(4, 6),
        "s": np.float32(2.5).reshape(()),
        "e": np.zeros((0, 4), "float32"),
    }
    return real, Checkpoint(write_safetensors(tmp_path / "m.safetensors", real))


VIEWS = {
    "transpose": lambda x: np.transpose(x["a"], (2, 0, 1)),
    "T": lambda x: x["k"].T,
    "swapaxes": lambda x: np.swapaxes(x["a"], 0, -1),
    "moveaxis": lambda x: np.moveaxis(x["a"], [0, 1], [2, 0]),
    "index": lambda x: x["a"][2, :, -1],
    "slice": lambda x: x["a"][1:5, ::3, 7:2],
    "steps": lambda x: x["a"][::-2, 6:0:-3, 1::4],
    "newaxis": lambda x: x["k"][None, ..., None, 3],
    "ellipsis": lambda x: x["a"][..., 4],
    "split_axis": lambda x: x["k"].reshape(3, 4, 20),
    "merge_axes": lambda x: x["a"].reshape(48, -1),
    "regroup": lambda x: x["k"].reshape(2, 6, 5, 4).transpose(0, 2, 1, 3),
    "flatten": lambda x: x["a"].flatten(),
    "expand": lambda x: np.expand_dims(x["k"], (0, 2)),
    "squeeze": lambda x: np.squeeze(x["k"][None, :, None]),
    "stack": lambda x: np.stack([x["a"], x["b"]], axis=1),
    "concat": lambda x: np.concatenate([x["a"], x["b"][:2]], axis=0),
    "concat_reshape": lambda x: np.concatenate([x["a"], x["b"]], 0).reshape(12, 80),
    "concat_slice": lambda x: np.concatenate([x["a"], x["b"]], 0)[4:9, 1:],
    "stack_swiglu": lambda x: np.stack(
        [
            np.concatenate([np.asarray(x["a"][e]), np.asarray(x["b"][e])])
            for e in range(6)
        ]
    ),
    "split": lambda x: np.split(x["a"], 3, axis=0)[1],
    "split_at": lambda x: np.split(x["k"], [5, 9], axis=1)[2],
    "flip": lambda x: np.flip(x["a"], axis=(0, 2)),
    "asarray": lambda x: np.asarray(x["k"], dtype="float32"),
    "asarray_list": lambda x: np.asarray([x["a"], x["b"]]),
    "astype": lambda x: x["i"].astype("int32"),
    "scale": lambda x: x["a"] * 0.5 + 1,
    "typed_scale": lambda x: x["k"] * np.float32(3.0),
    "reflected": lambda x: 1.0 - x["k"],
    "exp": lambda x: np.exp(x["a"]).astype(BF16).T,
    "scale_then_stack": lambda x: np.stack([x["a"] * 2, -x["b"]]),
    "scalar": lambda x: x["s"].reshape(1),
    "empty": lambda x: x["e"].T,
    "unpack": lambda x: next(iter(x["a"])),
}


@pytest.mark.parametrize("name", VIEWS)
def test_moves_match_numpy_and_read_nothing(state, name):
    real, traced = state
    traced.materialize = None  # any read would fail
    for array in traced.values():
        array._reader = None
    with tracing():
        got = VIEWS[name](traced)
        want = VIEWS[name](real)
    assert isinstance(got, TracedArray)
    assert (got.shape, got.dtype) == (want.shape, want.dtype)
    plan = Plan({"w": got}, traced.files)
    plan.validate()
    assert same(plan.load()["w"], want)


COMPUTED = {
    "matmul": lambda x: x["a"][0] @ x["b"][0].T,
    "sum_of_two": lambda x: x["a"] + x["b"],
    "square": lambda x: x["a"] * x["a"],
    "fancy": lambda x: x["k"][[3, 1, 2]],
    "mask": lambda x: x["i"][x["i"] > 5],
    "mean": lambda x: x["a"].mean(axis=0),
    "repeat": lambda x: np.repeat(x["i"], 3, axis=0),
    "fortran": lambda x: x["k"].reshape(20, 12, order="F"),
    "transposed_merge": lambda x: x["a"].T.reshape(80, 6),
    "mixed_stack": lambda x: np.stack([x["a"][0], np.zeros((8, 10), "float32")]),
    "float": lambda x: np.asarray(float(x["s"])),
}


@pytest.mark.parametrize("name", COMPUTED)
def test_anything_else_uses_the_real_values(state, name):
    real, traced = state
    with tracing():
        got = VIEWS.get(name, COMPUTED[name])(traced)
        want = COMPUTED[name](real)
    assert same(np.asarray(got), want)


def test_random_programs(state):
    """Long random chains of moves agree with numpy, whatever they are."""
    real, traced = state
    rng = np.random.default_rng(1)
    kept = 0
    for _ in range(400):
        want, got = real["a"], traced["a"]
        other = real["b"], traced["b"]
        for _ in range(rng.integers(1, 9)):
            op = rng.integers(0, 6)
            if op == 0 and want.ndim:
                axes = tuple(rng.permutation(want.ndim).tolist())
                step = lambda x, _: x.transpose(axes)  # noqa: E731
            elif op == 1 and want.ndim:
                key = tuple(
                    slice(
                        *sorted(rng.integers(0, n + 1, 2).tolist()),
                        int(rng.integers(1, 3)),
                    )
                    if rng.random() < 0.7
                    else slice(None, None, -1)
                    for n in want.shape
                )
                step = lambda x, _: x[key]  # noqa: E731
            elif op == 2 and want.size:
                shape = random_shape(rng, want.size)
                step = lambda x, _: x.reshape(shape)  # noqa: E731
            elif op == 3 and want.ndim and want.ndim < 6:
                axis = int(rng.integers(0, want.ndim))
                step = lambda x, _: np.concatenate([x, x[::-1]], axis=axis)  # noqa: E731
            elif op == 4 and want.ndim < 5:
                axis = int(rng.integers(0, want.ndim + 1))
                step = lambda x, _: np.stack([x, x * 2], axis=axis)  # noqa: E731
            elif want.shape == other[0].shape:
                step = lambda x, o: np.concatenate([o, x], axis=1)  # noqa: E731
            else:
                continue
            if want.size > 20_000:
                break
            want, got = step(want, other[0]), step(got, other[1])
        kept += isinstance(got, TracedArray)
        if isinstance(got, TracedArray):
            plan = Plan({"w": got}, traced.files)
            plan.validate()
            got = plan.load()["w"]
        assert same(got, want)
    assert kept > 250


def random_shape(rng, size):
    shape = []
    while size > 1:
        factors = [f for f in range(2, size + 1) if size % f == 0]
        shape.append(int(rng.choice(factors)))
        size //= shape[-1]
        if rng.random() < 0.2:
            shape.append(1)
    return tuple(shape)


def test_tracing_restores_numpy():
    before = np.asarray, np.array
    with pytest.raises(KeyError), tracing():
        assert np.asarray is not before[0]
        assert np.asarray([1, 2]).tolist() == [1, 2]
        raise KeyError
    assert (np.asarray, np.array) == before


def test_torch_methods_stay_missing(state):
    _, traced = state
    assert not hasattr(traced["a"], "cpu")
    assert not hasattr(traced["a"], "float")


# Arrays that a converter creates and fills


def fills(state):
    a, b = state["a"], state["b"]
    whole = np.empty((2, *a.shape), a.dtype)
    whole[0] = a
    whole[1, :3] = b[:3]
    whole[1, 3:] = b[3:]
    column = np.zeros((a.shape[0], 2, a.shape[1]), "float64")
    column[:, 0] = a
    column[:, -1, :] = b
    partly = np.zeros((3, *a.shape), a.dtype)
    partly[1] = a
    steps = np.empty((a.shape[0] * 2, a.shape[1]), a.dtype)
    steps[0::2] = a
    steps[1::2] = b
    numbers = np.zeros(a.shape, a.dtype)
    numbers[...] = a
    numbers[0, 0] = 7
    scaled = np.empty(a.shape, a.dtype)
    scaled[:] = a
    scaled *= 2
    reused = np.empty(a.shape, a.dtype)
    reused[:] = a
    first = np.array(reused)
    reused[:] = b
    return {
        "whole": whole.transpose(0, 2, 1),
        "stacked": np.stack([whole[0], whole[1]], axis=1),
        "column": column,
        "partly": partly,
        "steps": steps,
        "numbers": numbers,
        "scaled": scaled + 1,
        "first": first,
        "reused": reused,
    }


def test_filled_arrays(tmp_path, rng, monkeypatch):
    from tests.zeroload.conftest import same, write_safetensors
    from zeromodels.conversion.zeroload import Checkpoint, TracedArray

    monkeypatch.setattr("zeromodels.conversion.zeroload.trace.CANVAS", 1)
    state = {n: rng.normal(size=(6, 5)).astype("float32") for n in "ab"}
    source = Checkpoint(write_safetensors(tmp_path / "m.safetensors", state))
    plan = source.compile(fills)
    moved = {name for name, array in plan.items() if isinstance(array, TracedArray)}
    assert moved == {"whole", "stacked", "column", "first"}
    got = plan.load()
    for name, want in fills(state).items():
        assert same(got[name], want), name


def test_change_after_view_is_refused(tmp_path, rng, monkeypatch):
    from tests.zeroload.conftest import write_safetensors
    from zeromodels.conversion.zeroload import Checkpoint

    monkeypatch.setattr("zeromodels.conversion.zeroload.trace.CANVAS", 1)
    state = {n: rng.normal(size=(6, 5)).astype("float32") for n in "ab"}
    source = Checkpoint(write_safetensors(tmp_path / "m.safetensors", state))

    def convert(state):
        array = np.empty((6, 5), "float32")
        array[:] = state["a"]
        view = array[1:]
        array[:] = state["b"]
        return {"view": view}

    with pytest.raises(NotImplementedError, match="after taking a view"):
        source.compile(convert)


def test_reshape_that_cuts_a_box(tmp_path, rng):
    """Reshapes for which numpy itself has to copy."""
    state = {"x": rng.normal(size=(12, 10)).astype("float32")}
    source = Checkpoint(write_safetensors(tmp_path / "m.safetensors", state))

    def convert(state):
        x = state["x"]
        fused = x.reshape(3, 4, 10)
        return {
            "strips": fused[:, 1:3].reshape(6, 10),
            "rope": x.reshape(3, 2, 2, 10).transpose(0, 2, 1, 3).reshape(12, -1),
            "turned": x.T.reshape(12, 10),
            "off_grid": x[2:9].reshape(-1)[3:64].reshape(61, 1),
            "refolded": x[1:, 3:].reshape(7, 11),
            "tail": x.reshape(-1)[7:117].reshape(5, 22),
            "backwards": x[::-1, 2:].reshape(8, 12),
        }

    plan = source.compile(convert)
    assert not plan.constants
    got = plan.load()
    for name, want in convert(state).items():
        assert same(got[name], want), name


def test_reshape_into_too_many_boxes_reads_the_values(tmp_path, rng, monkeypatch):
    monkeypatch.setattr("zeromodels.conversion.zeroload.trace.MAX_CUTS", 5)
    state = {"x": rng.normal(size=(12, 10)).astype("float32")}
    source = Checkpoint(write_safetensors(tmp_path / "m.safetensors", state))
    plan = source.compile(lambda s: {"x": s["x"].T.reshape(12, 10)})
    assert plan.constants == ["x"]
    assert same(plan.load()["x"], state["x"].T.reshape(12, 10))


def factorizations(n, rng):
    shape = []
    while n > 1 and len(shape) < 4:
        divisors = [d for d in range(2, n + 1) if n % d == 0]
        shape.append(int(rng.choice(divisors)))
        n //= shape[-1]
    return (*shape, n) if n > 1 or not shape else tuple(shape)


@pytest.mark.parametrize("seed", range(40))
def test_random_chains_of_moves(tmp_path, seed):
    """Any chain of slices, transposes and reshapes gives what numpy gives."""
    rng = np.random.default_rng(seed)
    shape = tuple(rng.choice([2, 3, 4, 6, 8, 12], 3))
    state = {"x": np.arange(np.prod(shape), dtype="int32").reshape(shape)}
    source = Checkpoint(write_safetensors(tmp_path / "m.safetensors", state))
    steps = []
    x = state["x"]
    for _ in range(6):
        kind = rng.integers(3)
        if kind == 0:
            key = tuple(
                slice(
                    int(rng.integers(0, n // 2 + 1)),
                    None,
                    int(rng.choice([1, 1, -1, 2])),
                )
                if rng.random() < 0.5
                else slice(None)
                for n in x.shape
            )
            step = operator.itemgetter(key)
        elif kind == 1:
            axes = rng.permutation(x.ndim).tolist()
            step = operator.methodcaller("transpose", axes)
        else:
            new = factorizations(x.size, rng)
            step = operator.methodcaller("reshape", new)
        if step(x).size == 0:
            continue
        x = step(x)
        steps.append(step)

    def convert(state):
        out = state["x"]
        for step in steps:
            out = step(out)
        return {"x": out}

    plan = source.compile(convert)
    assert not plan.constants
    plan.validate()
    assert same(plan.load()["x"], x)
