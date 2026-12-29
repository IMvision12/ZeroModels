"""Run a checkpoint converter on arrays that hold no data.

A converter mostly moves values around: transpose this, stack those experts, split
that fused projection. :class:`TracedArray` stands in for a checkpoint tensor and
records those moves instead of doing them, so running an unmodified converter once
yields a map from every checkpoint byte to its place in the model.

A traced array is a set of :class:`Piece` boxes. Each box says "these elements come
from that tensor, starting here, with these strides". Every view operation (transpose,
slice, reshape, stack, concatenate) maps boxes to boxes, so the record stays exact and
small however long the converter is.

A converter may also create an array and fill it part by part. :class:`Canvas` stands in
for that one and records what went where.

An operation that is not a move (a matmul, a sort) reads the real values and carries
on with a plain numpy array, so tracing changes how much is read, never the result.
"""

import contextlib
import math
import operator
from dataclasses import dataclass, replace

import numpy as np

from zeromodels.conversion.zeroload.kernels import as_dtype, empty, zeros


@dataclass(frozen=True)
class Tensor:
    """A tensor in a source file: ``offset`` and ``size`` are bytes in ``file``.

    With a ``codecs.Code`` the file holds a compressed form, and
    ``shape`` and ``dtype`` are those of the values it decodes to.
    """

    name: str
    file: int
    offset: int
    shape: tuple
    dtype: np.dtype
    code: object = None

    @property
    def bits(self):
        """Stored bits per item."""
        return self.code.bits if self.code else self.dtype.itemsize * 8

    @property
    def size(self):
        return math.prod(self.shape) * self.bits // 8


@dataclass(frozen=True)
class Piece:
    """The box ``start : start + shape`` of an array, read from ``tensor``.

    Element ``i`` of the box is element ``offset + sum(i * strides)`` of the tensor,
    in items. ``ops`` are applied to the values on the way.
    """

    start: tuple
    shape: tuple
    tensor: Tensor
    offset: int
    strides: tuple
    ops: tuple = ()


# Arrays that a converter creates below this size are ordinary numpy arrays.
CANVAS = 1 << 20
# A reshape that would cut a tensor into more boxes than this reads the values instead.
MAX_CUTS = 4096

# Elementwise functions whose result on a part equals the same part of the result.
ELEMENTWISE = frozenset(
    "add subtract multiply divide negative positive absolute reciprocal sqrt square "
    "exp exp2 expm1 log log2 log1p tanh".split()
)


def apply_ops(values, ops):
    """Apply a piece's recorded ``ops`` to a numpy array, with numpy's own rules."""
    for op in ops:
        if op[0] == "cast":
            values = values.astype(as_dtype(op[1]))
            continue
        name, args = op[0], op[1]
        if name not in ELEMENTWISE:
            raise ValueError(f"Unknown operation {name!r} in a weight map.")
        values = getattr(np, name)(
            *(values if a is None else _load_scalar(a) for a in args)
        )
    return values


def _dump_scalar(value):
    """A scalar as ``(dtype name or None, value)``. Python numbers keep ``None``: numpy
    lets the array decide the result dtype for them, but not for a typed scalar."""
    if type(value) in (int, float, bool):
        return (None, value)
    value = np.asarray(value)
    return (value.dtype.name, value.item())


def _load_scalar(value):
    dtype, number = value
    return number if dtype is None else as_dtype(dtype).type(number)


class NotAView(Exception):
    """The operation cannot be written as boxes of the source tensors."""


class _Cut(Exception):
    """A box does not stay a box; cutting it across ``axis`` at ``cuts`` may help."""

    def __init__(self, axis, cuts):
        self.axis, self.cuts = axis, cuts


class TracedArray(np.lib.mixins.NDArrayOperatorsMixin):
    """An array described by where its values live. See the module docstring."""

    __array_priority__ = 1000

    def __init__(self, shape, dtype, pieces, reader=None):
        self.shape = tuple(int(n) for n in shape)
        self.dtype = as_dtype(dtype)
        self.pieces = pieces
        self._reader = reader

    @classmethod
    def from_tensor(cls, tensor, reader=None):
        pieces = []
        if math.prod(tensor.shape):
            zero = (0,) * len(tensor.shape)
            pieces = [Piece(zero, tensor.shape, tensor, 0, _c_strides(tensor.shape))]
        return cls(tensor.shape, tensor.dtype, pieces, reader)

    def _new(self, shape, pieces, dtype=None):
        return TracedArray(shape, dtype or self.dtype, pieces, self._reader)

    def __repr__(self):
        return (
            f"TracedArray(shape={self.shape}, dtype={self.dtype.name}, "
            f"pieces={len(self.pieces)})"
        )

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        return math.prod(self.shape)

    @property
    def itemsize(self):
        return self.dtype.itemsize

    @property
    def nbytes(self):
        return self.size * self.itemsize

    @property
    def T(self):
        return self.transpose()

    def __len__(self):
        if not self.shape:
            raise TypeError("len() of unsized object")
        return self.shape[0]

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    # Real values

    def materialize(self):
        """Read the real values. Used when an operation is more than a move."""
        if self._reader is None:
            raise RuntimeError(
                "This operation needs the real values of a checkpoint tensor, but the "
                "trace has no reader to fetch them."
            )
        return self._reader(self)

    def __array__(self, dtype=None, copy=None):
        values = self.materialize()
        return values if dtype is None else values.astype(dtype)

    def item(self):
        return self.materialize().item()

    def __float__(self):
        return float(self.item())

    def __int__(self):
        return int(self.item())

    def __bool__(self):
        return bool(self.materialize())

    # Moves

    def transpose(self, *axes):
        if len(axes) == 1 and (axes[0] is None or isinstance(axes[0], (tuple, list))):
            axes = axes[0]
        axes = axes or range(self.ndim)[::-1]
        axes = tuple(_axis(a, self.ndim) for a in axes)
        if sorted(axes) != list(range(self.ndim)):
            raise ValueError("axes don't match array")

        def pick(values):
            return tuple(values[a] for a in axes)

        return self._new(
            pick(self.shape),
            [
                replace(
                    p, start=pick(p.start), shape=pick(p.shape), strides=pick(p.strides)
                )
                for p in self.pieces
            ],
        )

    def swapaxes(self, a, b):
        axes = list(range(self.ndim))
        a, b = _axis(a, self.ndim), _axis(b, self.ndim)
        axes[a], axes[b] = axes[b], axes[a]
        return self.transpose(axes)

    def reshape(self, *shape, order="C", copy=None):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        shape = [operator.index(n) for n in shape]
        if order != "C":
            return self.materialize().reshape(shape, order=order)
        if -1 in shape:
            known = -math.prod(shape)
            if shape.count(-1) > 1 or not known or self.size % known:
                raise ValueError(f"cannot reshape {self.shape} into {tuple(shape)}")
            shape[shape.index(-1)] = self.size // known
        if math.prod(shape) != self.size:
            raise ValueError(f"cannot reshape {self.shape} into {tuple(shape)}")
        if not self.size:
            return self._new(shape, [])
        todo, pieces = self.pieces[::-1], []
        while todo:
            piece = todo.pop()
            try:
                pieces.append(_reshape_piece(piece, self.shape, tuple(shape)))
            except _Cut as cut:
                todo += _cut_piece(piece, cut.axis, cut.cuts)[::-1]
                if len(todo) + len(pieces) > MAX_CUTS + len(self.pieces):
                    return self.materialize().reshape(shape)
        return self._new(shape, pieces)

    def ravel(self, order="C"):
        return self.reshape(-1, order=order)

    def flatten(self, order="C"):
        return self.reshape(-1, order=order)

    def squeeze(self, axis=None):
        if axis is None:
            drop = {i for i, n in enumerate(self.shape) if n == 1}
        else:
            axis = axis if isinstance(axis, (tuple, list)) else (axis,)
            drop = {_axis(a, self.ndim) for a in axis}
            if any(self.shape[a] != 1 for a in drop):
                raise ValueError("cannot squeeze an axis with size other than one")
        return self[tuple(0 if i in drop else slice(None) for i in range(self.ndim))]

    def copy(self, order="C"):
        return self

    def astype(self, dtype, *args, **kwargs):
        dtype = as_dtype(dtype)
        if dtype == self.dtype:
            return self
        return self._with_op(("cast", dtype.name), dtype)

    def _with_op(self, op, dtype):
        pieces = [replace(p, ops=(*p.ops, op)) for p in self.pieces]
        return self._new(self.shape, pieces, dtype)

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        try:
            return self._view(key)
        except NotAView:
            return self.materialize()[key]

    def _view(self, key):
        axes, fixed = _parse_key(key, self.shape)
        pieces = []
        for piece in self.pieces:
            cut = _slice_piece(piece, axes, fixed)
            if cut is not None:
                pieces.append(cut)
        return self._new([a[3] for a in axes], pieces)

    # numpy protocols

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        others = [x for x in inputs if x is not self]
        if (
            method == "__call__"
            and not kwargs
            and ufunc.nout == 1
            and ufunc.__name__ in ELEMENTWISE
            and len(others) == len(inputs) - 1
            and all(np.ndim(x) == 0 and not isinstance(x, TracedArray) for x in others)
        ):
            args = tuple(None if x is self else _dump_scalar(x) for x in inputs)
            op = (ufunc.__name__, args)
            with np.errstate(all="ignore"):
                dtype = apply_ops(np.ones(1, self.dtype), [op]).dtype
            return self._with_op(op, dtype)
        inputs = [_real(x) for x in inputs]
        kwargs = {k: _real(v) for k, v in kwargs.items()}
        return getattr(ufunc, method)(*inputs, **kwargs)

    def __array_function__(self, func, types, args, kwargs):
        handler = _FUNCTIONS.get(func)
        if handler is not None:
            try:
                return handler(*args, **kwargs)
            except NotAView:
                pass
        return func(*_real(args), **{k: _real(v) for k, v in kwargs.items()})

    def __getattr__(self, name):
        # Reductions and the rest of the ndarray interface work on the real values.
        # Anything else must stay missing: converters probe for torch methods.
        if name.startswith("_") or not hasattr(np.ndarray, name):
            raise AttributeError(f"'TracedArray' object has no attribute {name!r}")
        return getattr(self.materialize(), name)


class Canvas(np.lib.mixins.NDArrayOperatorsMixin):
    """An array made by ``np.empty`` or ``np.zeros`` that a converter fills in parts.

    As long as whole boxes of checkpoint values are assigned it only records them, and
    becomes a :class:`TracedArray` when used. Anything else (a mask, single numbers, a
    part left empty) turns it into the real array it stands for.
    """

    __array_priority__ = 1001

    def __init__(self, shape, dtype, zeros):
        self.shape = tuple(int(n) for n in shape)
        self.dtype = as_dtype(dtype)
        self._zeros = zeros
        self._parts = []  # (key, TracedArray, pieces in canvas coordinates)
        self._values = None
        self._viewed = False

    ndim = TracedArray.ndim
    size = TracedArray.size
    itemsize = TracedArray.itemsize
    nbytes = TracedArray.nbytes
    __len__ = TracedArray.__len__

    def __repr__(self):
        return f"Canvas(shape={self.shape}, dtype={self.dtype.name})"

    def settle(self):
        """The content so far: a :class:`TracedArray` or a real array."""
        if self._values is None:
            pieces = [piece for part in self._parts for piece in part[2]]
            boxes = [(piece.start, piece.shape) for piece in pieces]
            if boxes and covers(boxes, (0,) * self.ndim, self.shape):
                reader = self._parts[0][1]._reader
                return TracedArray(self.shape, self.dtype, pieces, reader)
            self._make_real()
        return self._values

    def _make_real(self):
        make = zeros if self._zeros else empty
        values = make(self.shape, self.dtype)
        for key, array, _ in self._parts:
            values[key] = array.materialize()
        self._values, self._parts = values, []

    def _view_of(self):
        self._viewed = True
        return self.settle()

    def __setitem__(self, key, value):
        if isinstance(value, Canvas):
            value = value.settle()
        if self._values is None and self._viewed:
            raise NotImplementedError(
                "This converter changes an array after taking a view of it, which "
                "cannot be followed. Fill the array first, or copy the view."
            )
        if self._values is None and isinstance(value, TracedArray):
            try:
                pieces = self._place(key, value)
            except NotAView:
                pass
            else:
                self._parts.append((key, value, pieces))
                return
        if self._values is None:
            self._make_real()
        self._values[key] = _real(value)

    def _place(self, key, value):
        axes, fixed = _parse_key(key if isinstance(key, tuple) else (key,), self.shape)
        region = tuple(axis[3] for axis in axes)
        if region != value.shape or any(a[0] is None or a[2] != 1 for a in axes):
            raise NotAView
        pieces = []
        for piece in value.astype(self.dtype).pieces:
            start, shape, strides = [0] * self.ndim, [1] * self.ndim, [0] * self.ndim
            for axis, index in fixed:
                start[axis] = index
            for (axis, first, _, _), s, n, t in zip(
                axes, piece.start, piece.shape, piece.strides
            ):
                start[axis], shape[axis], strides[axis] = first + s, n, t
            box = {"start": start, "shape": shape, "strides": strides}
            pieces.append(replace(piece, **{k: tuple(v) for k, v in box.items()}))
        return pieces

    def __getitem__(self, key):
        return self._view_of()[key]

    def __iter__(self):
        return iter(self._view_of())

    def __array__(self, dtype=None, copy=None):
        values = _real(self.settle())
        return values if dtype is None else values.astype(dtype)

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kwargs):
        inputs = [_settled(x) for x in inputs]
        if out is None:
            return getattr(ufunc, method)(*inputs, **kwargs)
        # In place, such as `canvas *= 2`.
        for target in out:
            if isinstance(target, Canvas) and target._values is None:
                target._make_real()
        out = tuple(t._values if isinstance(t, Canvas) else t for t in out)
        getattr(ufunc, method)(*map(_real, inputs), out=out, **kwargs)
        return self

    def __array_function__(self, func, types, args, kwargs):
        self._viewed = True
        return func(*_settled(args), **{k: _settled(v) for k, v in kwargs.items()})

    def __getattr__(self, name):
        if name.startswith("_") or not hasattr(np.ndarray, name):
            raise AttributeError(f"'Canvas' object has no attribute {name!r}")
        if name in ("astype", "copy"):
            return getattr(self.settle(), name)
        return getattr(self._view_of(), name)


def _settled(value):
    if isinstance(value, Canvas):
        return value.settle()
    if type(value) in (list, tuple):
        return type(value)(_settled(v) for v in value)
    return value


def covers(boxes, start, shape):
    """Whether ``boxes`` fill ``start : start + shape`` without holes or overlap.

    Recursively cuts the region wherever a full cross-section separates the boxes,
    which any mix of stacking, concatenating and slicing leaves behind.
    """
    if len(boxes) == 1:
        return boxes[0] == (start, shape)
    if sum(math.prod(box[1]) for box in boxes) != math.prod(shape):
        return False
    for axis in range(len(shape)):
        boxes = sorted(boxes, key=lambda box: box[0][axis])
        groups, end = [], None
        for box in boxes:
            if end is None or box[0][axis] >= end:
                groups.append([])
                end = box[0][axis]
            groups[-1].append(box)
            end = max(end, box[0][axis] + box[1][axis])
        if len(groups) == 1:
            continue
        at = start[axis]
        for group in groups:
            stop = max(b[0][axis] + b[1][axis] for b in group)
            if group[0][0][axis] != at:
                return False
            region = (*start[:axis], at, *start[axis + 1 :])
            extent = (*shape[:axis], stop - at, *shape[axis + 1 :])
            if not covers(group, region, extent):
                return False
            at = stop
        return at == start[axis] + shape[axis]
    return False


def _real(value):
    if isinstance(value, Canvas):
        value = value.settle()
    if isinstance(value, TracedArray):
        return value.materialize()
    if type(value) in (list, tuple):
        return type(value)(_real(v) for v in value)
    return value


def _parse_key(key, shape):
    """What a basic index selects: per output axis ``(source axis, first, step, length)``,
    where a new axis has source ``None``, and per indexed axis ``(axis, index)``."""
    if any(not _is_basic(k) for k in key):
        raise NotAView
    used = sum(k is not None and k is not Ellipsis for k in key)
    if used > len(shape):
        raise IndexError(f"too many indices for a {len(shape)}-D array")
    if Ellipsis not in key:
        key = (*key, Ellipsis)
    at = key.index(Ellipsis)
    key = (*key[:at], *[slice(None)] * (len(shape) - used), *key[at + 1 :])
    axes, fixed, source = [], [], 0
    for k in key:
        if k is None:
            axes.append((None, 0, 1, 1))
            continue
        n = shape[source]
        if isinstance(k, slice):
            first, stop, step = k.indices(n)
            axes.append((source, first, step, len(range(first, stop, step))))
        else:
            k = operator.index(k)
            if not -n <= k < n:
                raise IndexError(f"index {k} is out of bounds for size {n}")
            fixed.append((source, k % n))
        source += 1
    return axes, fixed


def _is_basic(key):
    if key is None or key is Ellipsis or isinstance(key, slice):
        return True
    if isinstance(key, (bool, np.bool_, np.ndarray, list, TracedArray)):
        return False
    return hasattr(key, "__index__")


def _axis(axis, ndim):
    axis = operator.index(axis)
    if not -ndim <= axis < ndim:
        raise np.exceptions.AxisError(axis, ndim)
    return axis % ndim


def _c_strides(shape):
    strides, step = [], 1
    for n in reversed(shape):
        strides.append(step)
        step *= n
    return tuple(reversed(strides))


def _slice_piece(piece, axes, fixed):
    offset = piece.offset
    for axis, index in fixed:
        index -= piece.start[axis]
        if not 0 <= index < piece.shape[axis]:
            return None
        offset += index * piece.strides[axis]
    start, shape, strides = [], [], []
    for axis, first, step, length in axes:
        if axis is None:
            start.append(0), shape.append(1), strides.append(0)
            continue
        # Output indices k with lo <= first + step * k < hi.
        lo, hi = piece.start[axis], piece.start[axis] + piece.shape[axis]
        if step > 0:
            a, b = -((first - lo) // step), (hi - 1 - first) // step
        else:
            a, b = -((hi - 1 - first) // -step), (first - lo) // -step
        a, b = max(a, 0), min(b, length - 1)
        if a > b:
            return None
        start.append(a), shape.append(b - a + 1)
        strides.append(step * piece.strides[axis])
        offset += (first + step * a - lo) * piece.strides[axis]
    return replace(
        piece,
        start=tuple(start),
        shape=tuple(shape),
        strides=tuple(strides),
        offset=offset,
    )


def _cut_piece(piece, axis, cuts):
    """``piece`` in parts, cut across ``axis`` at the relative positions ``cuts``."""
    edges = [0, *cuts, piece.shape[axis]]
    parts = []
    for first, stop in zip(edges[:-1], edges[1:]):
        start, shape = list(piece.start), list(piece.shape)
        start[axis] += first
        shape[axis] = stop - first
        offset = piece.offset + first * piece.strides[axis]
        parts.append(
            replace(piece, start=tuple(start), shape=tuple(shape), offset=offset)
        )
    return parts


def _reshape_piece(piece, old, new):
    """The same box after its array went from shape ``old`` to ``new``. Raises
    :class:`_Cut` when it falls apart.

    Works through the smallest runs of axes with equal products, e.g. ``(12, 5) ->
    (3, 4, 5)`` is ``12 -> 3 x 4`` then ``5 -> 5``.
    """
    start, shape, strides = [], [], []
    i = j = 0
    while i < len(old) or j < len(new):
        i0, j0 = i, j
        a = b = 1
        if i < len(old):
            a, i = old[i], i + 1
        if j < len(new):
            b, j = new[j], j + 1
        while a != b:
            if a < b:
                a, i = a * old[i], i + 1
            else:
                b, j = b * new[j], j + 1
        # Swallow trailing ones so that no group is left with only one side.
        while i < len(old) and old[i] == 1:
            i += 1
        while j < len(new) and new[j] == 1:
            j += 1
        try:
            s, n, t = _reshape_group(
                old[i0:i],
                new[j0:j],
                piece.start[i0:i],
                piece.shape[i0:i],
                piece.strides[i0:i],
            )
        except _Cut as cut:
            raise _Cut(i0 + cut.axis, cut.cuts) from None
        start += s
        shape += n
        strides += t
    return replace(
        piece, start=tuple(start), shape=tuple(shape), strides=tuple(strides)
    )


def _reshape_group(old, new, start, shape, strides):
    # Read the old axes as one run of elements: `first`, `length` and one stride.
    axes = [(*a, i) for i, a in enumerate(zip(old, start, shape, strides)) if a[0] != 1]
    wide = [a for a in axes if a[2] > 1]
    if not axes:
        first, length, stride = 0, 1, 0
    else:
        full, first, length, stride, _ = axes[-1]
        for size, begin, count, step, axis in reversed(axes[:-1]):
            whole = length == full
            if count == 1:
                # One index of this axis: any run inside it stays contiguous.
                first += begin * full
            elif whole and step == stride * full:
                first, length = begin * full, count * full
            else:
                raise _Cut(axis, range(1, count))
            full *= size
    # Cut that run into the new axes, innermost first.
    out, unit = [], 1
    for size in reversed(new):
        begin, stop = first % size, first % size + length
        if stop <= size:
            out.append((begin, length, stride))
            first, length = first // size, 1
        elif begin == 0 and length % size == 0:
            out.append((0, size, stride))
            first, length = first // size, length // size
        elif len(wide) > 1:
            raise _Cut(wide[0][4], range(1, wide[0][2]))
        else:
            # Off the grid of the new axes: cut at its first and last line.
            lines = {(size - begin) * unit, (stop // size * size - begin) * unit}
            total = length * unit
            raise _Cut(wide[0][4], sorted(n for n in lines if 0 < n < total))
        stride, unit = stride * size, unit * size
    out.reverse()
    return tuple([axis[k] for axis in out] for k in range(3))


# numpy functions that are moves


def _concatenate(arrays, axis=0, out=None, dtype=None, casting=None):
    arrays = _settled(list(arrays))
    if out is not None or axis is None or not all(_is_traced(a) for a in arrays):
        raise NotAView
    axis = _axis(axis, arrays[0].ndim)
    dtype = as_dtype(dtype) if dtype else np.result_type(*(a.dtype for a in arrays))
    pieces, at = [], 0
    for array in arrays:
        rest = array.shape[:axis] + array.shape[axis + 1 :]
        if rest != arrays[0].shape[:axis] + arrays[0].shape[axis + 1 :]:
            raise ValueError("all the input array dimensions must match exactly")
        for p in array.astype(dtype).pieces:
            start = list(p.start)
            start[axis] += at
            pieces.append(replace(p, start=tuple(start)))
        at += array.shape[axis]
    shape = list(arrays[0].shape)
    shape[axis] = at
    return arrays[0]._new(shape, pieces, dtype)


def _stack(arrays, axis=0, out=None, **kwargs):
    arrays = _settled(list(arrays))
    if not all(_is_traced(a) for a in arrays):
        raise NotAView
    return _concatenate([_expand_dims(a, axis) for a in arrays], axis, out, **kwargs)


def _expand_dims(a, axis):
    axis = axis if isinstance(axis, (tuple, list)) else (axis,)
    ndim = a.ndim + len(axis)
    new = {_axis(x, ndim) for x in axis}
    return a[tuple(None if i in new else slice(None) for i in range(ndim))]


def _split(a, indices_or_sections, axis=0):
    axis = _axis(axis, a.ndim)
    n = a.shape[axis]
    if np.ndim(indices_or_sections) == 0:
        parts = operator.index(indices_or_sections)
        if n % parts:
            raise ValueError("array split does not result in an equal division")
        cuts = range(n // parts, n, n // parts)
    else:
        cuts = [int(i) for i in indices_or_sections]
    edges = [0, *cuts, n]
    lead = (slice(None),) * axis
    return [a[(*lead, slice(i, j))] for i, j in zip(edges[:-1], edges[1:])]


def _moveaxis(a, source, destination):
    # Let numpy work out the order on the axis numbers themselves.
    probe = np.empty(range(2, a.ndim + 2), "V0")
    return a.transpose([n - 2 for n in np.moveaxis(probe, source, destination).shape])


def _flip(m, axis=None):
    axis = range(m.ndim) if axis is None else axis
    axis = axis if isinstance(axis, (tuple, list, range)) else (axis,)
    flip = {_axis(a, m.ndim) for a in axis}
    return m[tuple(slice(None, None, -1 if i in flip else 1) for i in range(m.ndim))]


def _is_traced(value):
    return isinstance(value, TracedArray)


_FUNCTIONS = {
    np.transpose: lambda a, axes=None: a.transpose(axes),
    np.swapaxes: lambda a, axis1, axis2: a.swapaxes(axis1, axis2),
    np.moveaxis: _moveaxis,
    np.reshape: lambda a, shape=None, order="C", **kw: a.reshape(shape, order=order),
    np.ravel: lambda a, order="C": a.ravel(order),
    np.squeeze: lambda a, axis=None: a.squeeze(axis),
    np.expand_dims: _expand_dims,
    np.concatenate: _concatenate,
    np.stack: _stack,
    np.split: _split,
    np.flip: _flip,
    np.copy: lambda a, order="K", subok=False: a,
    np.shape: lambda a: a.shape,
    np.ndim: lambda a: a.ndim,
    np.size: lambda a, axis=None: a.size if axis is None else a.shape[axis],
}


@contextlib.contextmanager
def tracing():
    """Let traced arrays pass through ``np.asarray`` and friends inside the block.

    numpy gives other array types no say in ``np.asarray(x)``, and converters call it
    everywhere, so it is wrapped for the duration. So are ``np.empty`` and ``np.zeros``:
    a large array starts as a :class:`Canvas`. Real arrays are unaffected.
    """
    converting = ("asarray", "array", "ascontiguousarray", "asanyarray")
    creating = ("empty", "zeros")
    originals = {name: getattr(np, name) for name in converting + creating}

    def wrap(name, original):
        def convert(a, dtype=None, *args, **kwargs):
            if isinstance(a, Canvas) and name == "array":
                a = a.settle()  # np.array copies
            if isinstance(a, (TracedArray, Canvas)):
                return a if dtype is None or a.dtype == dtype else a.astype(dtype)
            if type(a) in (list, tuple) and a and all(map(_is_traced, _settled(a))):
                stacked = np.stack(a)
                return stacked if dtype is None else stacked.astype(dtype)
            return original(a, dtype, *args, **kwargs)

        return convert

    def create(name, original):
        def make(shape, dtype=float, *args, **kwargs):
            dims = shape if isinstance(shape, (tuple, list)) else (shape,)
            if not args and not kwargs and all(hasattr(n, "__index__") for n in dims):
                if math.prod(map(int, dims)) * as_dtype(dtype).itemsize >= CANVAS:
                    return Canvas(dims, dtype, zeros=name == "zeros")
            return original(shape, dtype, *args, **kwargs)

        return make

    for name, original in originals.items():
        wrapper = wrap if name in converting else create
        setattr(np, name, wrapper(name, original))
    try:
        yield
    finally:
        for name, original in originals.items():
            setattr(np, name, original)
