"""Stream source bytes to their final place.

The work is cut three times, so that memory never depends on the size of a tensor:

* A *task* is up to 32 MB of consecutive bytes of one file: one request. Small loads
  use smaller tasks, to keep every connection busy.
* A *tile* is up to 2 MB of a task. When its bytes have arrived they are copied to
  their place in the weight, transposed and converted on the way, and forgotten.
* A tile that needs neither is not copied at all: the socket writes into the weight.

So a loader thread needs one 2 MB buffer whether the model is 1 GB or 1 TB. Copying a
tile twice gives the same result, so a failed request simply starts again at the first
tile that is missing. The same goes for a slow one: connections to a CDN differ in speed
by more than ten times, and one that falls far behind the others is replaced.
"""

import math
import operator
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np

from zeromodels.conversion.zeroload import kernels
from zeromodels.conversion.zeroload.sources import RETRIES, TransientError, wait_after
from zeromodels.conversion.zeroload.trace import TracedArray, apply_ops

TASK = 32 << 20
TILE = 2 << 20
GAP = 256 << 10  # read through a smaller hole rather than start a new request
SLOW = 0.25  # replace a connection below this fraction of the average speed
SLOW_AFTER = 2.0  # seconds before a connection is judged
MAX_REPLACED = 3  # per task
MEMORY = 2 << 30  # for weights of a staged sink that are not complete


class _TooSlow(Exception):
    pass


@dataclass
class Stats:
    """What a load did. ``replaced`` counts connections dropped for being slow.
    ``peak_staged`` is the most memory held by weights that were
    waiting to be handed over; it is 0 when weights are written in place.
    ``bytes_linked`` is the size of the weights that stay in their file."""

    bytes_read: int = 0
    bytes_linked: int = 0
    requests: int = 0
    retries: int = 0
    replaced: int = 0
    seconds: float = 0.0
    peak_staged: int = 0

    @property
    def speed(self):
        """Average MB/s."""
        return self.bytes_read / 1e6 / max(self.seconds, 1e-9)

    def add(self, other):
        """Count what another load did for the same model."""
        for name in vars(self):
            combine = max if name == "peak_staged" else operator.add
            setattr(self, name, combine(getattr(self, name), getattr(other, name)))


class ArraySink:
    """Collects weights in ``arrays``. The base class of every destination.

    ``open`` returns the C-contiguous array to fill and ``close`` receives it once it
    is complete. Both are called on the thread that called ``load``: Keras keeps the
    current device and distribution per thread. Weights of a sink that is ``staged`` are
    temporary: the engine limits how many are open at a time.
    """

    staged = False

    def __init__(self):
        self.arrays = {}

    def open(self, name, shape, dtype):
        return kernels.empty(shape, dtype)

    def close(self, name, array):
        self.arrays[name] = array

    def finish(self):
        """Called by the owner of the sink after the last weight."""


@dataclass
class _Target:
    name: str
    order: int
    array: TracedArray
    missing: int
    values: np.ndarray = None
    flat: np.ndarray = None
    lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class _Task:
    file: int
    start: int
    stop: int
    parts: list  # (target, piece), by source address

    def targets(self):
        return {id(t): t for t, _ in self.parts}.values()


def items(piece):
    """First and last-plus-one item of the source tensor that a piece reads."""
    low = high = piece.offset
    for n, stride in zip(piece.shape, piece.strides):
        if stride < 0:
            low += stride * (n - 1)
        else:
            high += stride * (n - 1)
    return low, high + 1


def span(piece):
    """First and last-plus-one byte of the source file that a piece reads."""
    low, high = items(piece)
    bits, at = piece.tensor.bits, piece.tensor.offset
    return at + low * bits // 8, at - (-high * bits // 8)


def split(piece, limit):
    """Cut a piece into boxes that each read at most ``limit`` consecutive bytes, in
    source order."""
    low, high = items(piece)
    most = max(1, limit * 8 // piece.tensor.bits)
    if high - low <= most:
        yield piece
        return
    axis = max(
        (a for a in range(len(piece.shape)) if piece.shape[a] > 1),
        key=lambda a: abs(piece.strides[a]),
    )
    n, stride = piece.shape[axis], piece.strides[axis]
    inner = (high - low) - abs(stride) * (n - 1)
    count = (most - inner) // abs(stride) + 1 if inner <= most else 1
    starts = range(0, n, count)
    for first in reversed(starts) if stride < 0 else starts:
        start, shape = list(piece.start), list(piece.shape)
        start[axis] += first
        shape[axis] = min(count, n - first)
        part = replace(
            piece,
            start=tuple(start),
            shape=tuple(shape),
            offset=piece.offset + first * stride,
        )
        yield from split(part, limit)


def _tasks(targets, limit):
    """Tasks of at most ``limit`` bytes that fill ``targets``."""
    by_file = defaultdict(list)
    for target in targets:
        for piece in target.array.pieces:
            for part in split(piece, limit):
                by_file[part.tensor.file].append((*span(part), target, part))
    tasks = []
    for file, parts in by_file.items():
        parts.sort(key=lambda part: part[:2])
        task = None
        for low, high, target, part in parts:
            if (
                task is None
                or low - task.stop > GAP
                or max(high, task.stop) - task.start > limit
            ):
                task = _Task(file, low, high, [])
                tasks.append(task)
            task.stop = max(task.stop, high)
            task.parts.append((target, part))
    # Finish weights in order, so that few are open at the same time.
    tasks.sort(key=lambda task: min(t.order for t, _ in task.parts))
    return tasks


def load(weights, files, sink, reader, workers=16, memory=MEMORY, progress=None):
    """Fill every weight in ``weights`` and hand it to ``sink``.

    Args:
        weights: ``{name: TracedArray or np.ndarray}``. An ndarray is a constant.
        files: The ``SourceFile`` list that the traced arrays refer to.
        sink: An :class:`ArraySink` or subclass.
        reader: A ``sources.Reader``.
        workers: Threads, each with its own connection. A link much faster than 1 Gbps
            may need more.
        memory: For a staged sink, bytes that may be waiting for the rest of their
            weight. A weight larger than this is loaded on its own.
        progress: Called with ``(bytes placed, total bytes)`` after each task.

    Returns:
        A :class:`Stats`.
    """
    began = time.perf_counter()
    targets = []
    for order, (name, array) in enumerate(weights.items()):
        if isinstance(array, TracedArray) and array.size:
            targets.append(_Target(name, order, array, array.size))
            continue
        out = sink.open(name, array.shape, array.dtype)
        if array.size:
            out[...] = array
        sink.close(name, out)
    run = _Run(files, sink, reader, memory, progress)
    run.total = sum(target.array.nbytes for target in targets)
    size = min(TASK, max(TILE, run.total // (4 * workers)))
    run.execute(_tasks(targets, size), workers)
    run.stats.seconds = time.perf_counter() - began
    return run.stats


class _Run:
    def __init__(self, files, sink, reader, memory, progress):
        self.files, self.sink, self.reader = files, sink, reader
        self.memory, self.progress = memory, progress
        self.stats = Stats()
        self.local = threading.local()
        self.changed = threading.Condition()
        self.active = self.staged = self.placed = self.total = 0
        self.complete = []
        self.flow_bytes = self.flow_seconds = 0
        self.error = None

    def execute(self, tasks, workers):
        with ThreadPoolExecutor(workers, "zeroload") as pool:
            try:
                for task in tasks:
                    if not self._admit(task, 2 * workers):
                        break
                    pool.submit(self._work, task)
                self._wait(lambda: not self.active)
            except BaseException as error:
                with self.changed:
                    self.error = self.error or error
                raise
        if self.error is not None:
            raise self.error

    def _admit(self, task, limit):
        new = [t for t in task.targets() if t.flat is None]
        need = sum(t.array.nbytes for t in new) if self.sink.staged else 0
        # With nothing running, waiting would be for ever: go over the limit.
        self._wait(
            lambda: (
                self.error
                or not self.active
                or (self.active < limit and self.staged + need <= self.memory)
            )
        )
        with self.changed:
            if self.error:
                return False
            self.active += 1
            self.staged += need
            self.stats.peak_staged = max(self.stats.peak_staged, self.staged)
        try:
            for t in new:
                t.values = self.sink.open(t.name, t.array.shape, t.array.dtype)
                t.flat = t.values.reshape(-1).view("uint8")
        except BaseException:
            with self.changed:
                self.active -= 1
            raise
        return True

    def _wait(self, ready):
        """Hand complete weights to the sink until ``ready()``."""
        while True:
            with self.changed:
                while not self.complete:
                    if ready():
                        return
                    self.changed.wait(1)  # wakes up, so that Ctrl+C works on Windows
                target = self.complete.pop()
            self.sink.close(target.name, target.values)
            target.values = target.flat = None
            if self.sink.staged:
                with self.changed:
                    self.staged -= target.array.nbytes

    def _work(self, task):
        error = None
        try:
            if self.error is None:
                self._transfer(task)
        except BaseException as caught:
            error = caught
        with self.changed:
            self.active -= 1
            self.error = self.error or error
            self.changed.notify_all()

    def _scales(self, task):
        """Values of the scale tensors that ``task`` needs to decode its bytes."""
        wanted = {p.tensor.code.scale for _, p in task.parts if p.tensor.code}
        if not wanted:
            return {}
        sink = ArraySink()
        run = _Run(self.files, sink, self.reader, self.memory, None)
        targets = [
            _Target(
                scale, order, TracedArray.from_tensor(scale), math.prod(scale.shape)
            )
            for order, scale in enumerate(sorted(wanted, key=lambda t: t.offset))
        ]
        for part in _tasks(targets, TASK):
            run.run_here(part)
        with self.changed:
            for name in ("bytes_read", "requests", "retries", "replaced"):
                total = getattr(self.stats, name) + getattr(run.stats, name)
                setattr(self.stats, name, total)
        return sink.arrays

    def run_here(self, task):
        self._admit(task, 1)
        self._work(task)
        self._wait(lambda: True)
        if self.error is not None:
            raise self.error

    def _transfer(self, task):
        scales = self._scales(task)
        tiles = [
            (*span(tile), target, tile)
            for target, part in task.parts
            for tile in split(part, TILE)
        ]
        tiles.sort(key=lambda tile: tile[:2])
        done = attempt = replaced = 0
        while True:
            before = done
            try:
                impatient = replaced < MAX_REPLACED
                for done in self._stream(task, tiles, done, impatient, scales):
                    if self.error is not None:
                        return
                break
            except _TooSlow:
                replaced += 1
                with self.changed:
                    self.stats.replaced += 1
            except TransientError as failure:
                attempt = attempt + 1 if done == before else 1
                if attempt > RETRIES:
                    raise
                with self.changed:
                    self.stats.retries += 1
                wait_after(failure, attempt)
        finished = defaultdict(int)
        for target, part in task.parts:
            finished[target.order] += math.prod(part.shape)
        for target in task.targets():
            self._finish(target, finished[target.order])

    def _finish(self, target, count):
        with target.lock:
            target.missing -= count
            complete = target.missing == 0
        with self.changed:
            self.placed += count * target.array.itemsize
            if complete:
                self.complete.append(target)
                self.changed.notify_all()
            if self.progress:
                self.progress(self.placed, self.total)

    def _stream(self, task, tiles, index, impatient, scales):
        """Place ``tiles[index:]``, yielding the number of tiles placed so far."""
        first = at = tiles[index][0]
        began = checked = time.perf_counter()
        stream = self.reader.open(self.files[task.file], at, task.stop)
        with self.changed:
            self.stats.requests += 1
        try:
            buffer = self._buffer(TILE)
            base = at  # source address of buffer[0]; the buffer holds base : at
            for number in range(index, len(tiles)):
                low, high, target, tile = tiles[number]
                while at < low:  # a hole
                    hole = min(low - at, len(buffer))
                    stream.readinto(buffer[:hole])
                    at = base = at + hole
                shared = number + 1 < len(tiles) and tiles[number + 1][0] < high
                direct = at == low and not shared and _is_contiguous(tile, target.array)
                if direct:
                    offset = _address(tile.start, target.array)
                    stream.readinto(target.flat[offset : offset + high - low])
                    at = base = high
                elif high > at:
                    if high - base > len(buffer):
                        kept = buffer[low - base : at - base].copy()
                        buffer = self._buffer(high - low)
                        buffer[: len(kept)] = kept
                        base = low
                    stream.readinto(buffer[at - base : high - base])
                    at = high
                if not direct:
                    place(tile, target.array, target.flat, buffer, base, scales)
                yield number + 1
                now = time.perf_counter()
                slow = self._is_slow(at - first, now - began, high - low, now - checked)
                checked = now
                if slow and impatient and at < task.stop:
                    raise _TooSlow
        except BaseException:
            stream.close()
            raise
        finally:
            with self.changed:
                self.stats.bytes_read += at - first

    def _is_slow(self, size, seconds, new_bytes, new_seconds):
        """Whether a connection that moved ``size`` bytes is far below the average."""
        with self.changed:
            self.flow_bytes += new_bytes
            self.flow_seconds += new_seconds
            average = self.flow_bytes / max(self.flow_seconds, 1e-9)
        return seconds > SLOW_AFTER and size / seconds < SLOW * average

    def _buffer(self, size):
        buffer = getattr(self.local, "buffer", None)
        if buffer is None or len(buffer) < size:
            buffer = self.local.buffer = kernels.empty(size, "uint8")
        return buffer


def _strides(shape, size):
    out = []
    for n in reversed(shape):
        out.append(size)
        size *= n
    return tuple(reversed(out))


def _address(start, array):
    strides = _strides(array.shape, array.itemsize)
    return sum(i * s for i, s in zip(start, strides))


def _is_contiguous(piece, array):
    if piece.ops or piece.tensor.code:
        return False
    size = array.itemsize
    axes = kernels.simplify(
        piece.shape,
        _strides(array.shape, size),
        [stride * size for stride in piece.strides],
    )
    return not axes or (len(axes) == 1 and axes[0][1] == axes[0][2] == size)


def place(piece, array, flat, buffer, base, scales):
    """Copy one piece into ``flat``, the bytes of ``array``. ``buffer`` holds the source
    file from byte ``base``."""
    low, high = span(piece)
    tensor = piece.tensor
    source = buffer[low - base : high - base]
    first = (low - tensor.offset) * 8 // tensor.bits  # item number of source[0]
    if tensor.code or piece.ops:
        with np.errstate(all="ignore"):
            if tensor.code:
                scale = scales[tensor.code.scale]
                values = tensor.code.decode(
                    source, first, tensor.shape, scale, tensor.dtype
                )
            else:
                values = source.view(tensor.dtype)
            values = apply_ops(values, piece.ops)
        source = values.view("uint8")
    size = array.itemsize
    kernels.copy(
        flat,
        _address(piece.start, array),
        source,
        (piece.offset - first) * size,
        piece.shape,
        _strides(array.shape, size),
        tuple(stride * size for stride in piece.strides),
        size,
    )


def read_array(array, files, reader):
    """The values of a single traced array."""
    sink = ArraySink()
    load({"": array}, files, sink, reader, workers=8)
    return sink.arrays[""]
