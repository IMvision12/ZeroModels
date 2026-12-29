import threading
import time

import numpy as np
import pytest

from tests.zeroload.conftest import same, write_safetensors
from zeromodels.conversion.zeroload import ArraySink, Checkpoint, Plan, engine, tracing
from zeromodels.conversion.zeroload.kernels import DTYPES

BF16 = DTYPES["BF16"]


@pytest.fixture
def tiny_chunks(monkeypatch):
    monkeypatch.setattr(engine, "TASK", 700)
    monkeypatch.setattr(engine, "TILE", 96)
    monkeypatch.setattr(engine, "GAP", 40)


def moe(rng, layers=3, experts=8):
    real = {}
    for layer in range(layers):
        for e in range(experts):
            for part in ("down", "gate", "up"):
                shape = (6, 10) if part != "down" else (10, 6)
                x = rng.standard_normal(shape).astype(BF16)
                real[f"{layer}.{e}.{part}"] = x
        real[f"{layer}.q"] = rng.standard_normal((9, 14)).astype("float32")
        real[f"{layer}.norm"] = rng.standard_normal(11).astype("float32")
    return real


def convert(x, layers=3, experts=8):
    out = {}
    for layer in range(layers):
        out[f"{layer}/gate_up"] = np.stack(
            [
                np.concatenate([x[f"{layer}.{e}.gate"], x[f"{layer}.{e}.up"]])
                for e in range(experts)
            ]
        )
        out[f"{layer}/down"] = np.stack(
            [x[f"{layer}.{e}.down"] for e in range(experts)]
        )
        out[f"{layer}/q"] = x[f"{layer}.q"].T.astype(BF16)
        out[f"{layer}/tied"] = x[f"{layer}.q"][:, ::-1]
        out[f"{layer}/norm"] = x[f"{layer}.norm"]
        out[f"{layer}/part"] = x[f"{layer}.q"][:, 3:5]
    out["constant"] = np.arange(5, dtype="int32")
    return out


@pytest.fixture
def case(tmp_path, rng):
    real = moe(rng)
    names = list(real)
    write_safetensors(tmp_path / "x-1.safetensors", {n: real[n] for n in names[::2]})
    write_safetensors(tmp_path / "x-2.safetensors", {n: real[n] for n in names[1::2]})
    checkpoint = Checkpoint(tmp_path)
    with tracing():
        plan = Plan(convert(checkpoint), checkpoint.files, {"note": "hi"})
    return plan, convert(real)


def check(got, want):
    assert list(got) == list(want)
    for name in want:
        assert same(got[name], want[name]), name


@pytest.mark.parametrize("workers", [1, 7])
def test_every_chunk_size_gives_the_same_weights(case, monkeypatch, workers):
    plan, want = case
    for task, tile, gap in (
        (700, 96, 40),
        (64, 2, 0),
        (10_000, 1, 10_000),
        (50, 700, 9),
    ):
        monkeypatch.setattr(engine, "TASK", task)
        monkeypatch.setattr(engine, "TILE", tile)
        monkeypatch.setattr(engine, "GAP", gap)
        check(plan.load(workers=workers), want)


def test_save_and_open(case, tmp_path):
    plan, want = case
    plan.save(tmp_path / "m.zmap")
    again = Plan.open(tmp_path / "m.zmap")
    assert again.meta == {"note": "hi"} and again.files == plan.files
    assert again.constants == ["constant"]
    check(again.load(), want)


def test_read_fetches_only_what_is_asked_for(case, monkeypatch):
    plan, want = case
    seen = []
    original = plan.reader.open
    monkeypatch.setattr(
        plan.reader, "open", lambda f, a, b: seen.append(b - a) or original(f, a, b)
    )
    monkeypatch.setattr(engine, "GAP", 0)
    expert = np.asarray(plan["1/gate_up"][5])
    assert same(expert, want["1/gate_up"][5])
    assert sum(seen) == expert.nbytes


def test_shards_add_up_to_the_whole(case, tiny_chunks):
    plan, want = case
    for name in ("0/q", "0/gate_up"):
        half = want[name].shape[1] // 2
        parts = [
            plan.shard({name: np.s_[:, cut]}).load()[name]
            for cut in (slice(None, half), slice(half, None))
        ]
        assert same(np.concatenate(parts, axis=1), want[name])


def test_staged_memory_stays_within_the_limit(case, tiny_chunks):
    plan, want = case

    class Staged(ArraySink):
        staged = True
        open_bytes = peak = 0
        lock = threading.Lock()

        def open(self, name, shape, dtype):
            array = super().open(name, shape, dtype)
            with self.lock:
                self.open_bytes += array.nbytes
                self.peak = max(self.peak, self.open_bytes)
            return array

        def close(self, name, array):
            time.sleep(0.001)
            super().close(name, array)
            with self.lock:
                self.open_bytes -= array.nbytes

    total = plan.nbytes
    for memory in (1, 3000, total):
        sink = Staged()
        stats = plan.load(sink, memory=memory, workers=5)
        check({n: sink.arrays[n] for n in want}, want)
        assert stats.peak_staged <= max(memory, 6000)
        assert memory == total or sink.peak < total


def test_a_failing_sink_stops_the_load(case, tiny_chunks):
    plan, _ = case

    class Broken(ArraySink):
        def close(self, name, array):
            if name == "1/down":
                raise MemoryError("full")

    with pytest.raises(MemoryError, match="full"):
        plan.load(Broken())


def test_a_changed_file_is_refused(case, tmp_path):
    from zeromodels.conversion.zeroload import SourceChanged

    plan, _ = case
    plan.save(tmp_path / "m.zmap")
    with open(tmp_path / "x-1.safetensors", "ab") as f:
        f.write(b"!")
    with pytest.raises(SourceChanged):
        Plan.open(tmp_path / "m.zmap").load()


def edit(piece, **changes):
    from dataclasses import replace

    return replace(piece, **changes)


@pytest.mark.parametrize(
    "tamper",
    [
        lambda ps: ps[:-1],
        lambda ps: [*ps[:-1], ps[0]],
        lambda ps: [edit(ps[0], offset=10**9), *ps[1:]],
        lambda ps: [edit(ps[0], offset=-1), *ps[1:]],
        lambda ps: [edit(ps[0], strides=(1, 10**6, 1)), *ps[1:]],
        lambda ps: [edit(ps[0], ops=(("cast", "float64"),)), *ps[1:]],
        lambda ps: [edit(ps[0], ops=(("fromfile", ()),)), *ps[1:]],
        lambda ps: [edit(ps[0], tensor=edit(ps[0].tensor, offset=10**9)), *ps[1:]],
        lambda ps: [edit(ps[0], tensor=edit(ps[0].tensor, file=9)), *ps[1:]],
    ],
)
def test_a_tampered_plan_is_refused(case, tmp_path, tamper):
    plan, _ = case
    plan["0/gate_up"].pieces = tamper(plan["0/gate_up"].pieces)
    plan.save(tmp_path / "bad.zmap")
    with pytest.raises(ValueError):
        Plan.open(tmp_path / "bad.zmap")
