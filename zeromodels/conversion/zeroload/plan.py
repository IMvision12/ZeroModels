"""A weight map: where every byte of a converted model lives in the original files.

A :class:`Plan` is a mapping ``{weight name: TracedArray}`` plus the list of files the
arrays point into. It behaves like the converted checkpoint (index it, slice it, load
it) but holds no weights, so a model of several TB is a file of a few MB.
"""

import io
import json
import math
import zipfile

import numpy as np

from zeromodels.conversion.zeroload.codecs import Code
from zeromodels.conversion.zeroload.engine import ArraySink, load, read_array
from zeromodels.conversion.zeroload.kernels import as_dtype
from zeromodels.conversion.zeroload.sources import Reader, SourceFile
from zeromodels.conversion.zeroload.trace import (
    Canvas,
    Piece,
    Tensor,
    TracedArray,
    apply_ops,
    covers,
)

FORMAT = "zeroload/1"
_COLUMNS = {
    "tensor_file": "int32",
    "tensor_offset": "int64",
    "tensor_dtype": "uint8",
    "tensor_ndim": "uint8",
    "tensor_shape": "int64",
    "tensor_scale": "int32",
    "weight_pieces": "int64",
    "piece_tensor": "int32",
    "piece_offset": "int64",
    "piece_ops": "int32",
    "piece_start": "int64",
    "piece_shape": "int64",
    "piece_strides": "int64",
}


class Plan(dict):
    """``{name: TracedArray or np.ndarray}`` with the ``files`` behind it.

    An ndarray is a constant that is not in the checkpoint (or that a converter
    computed); it is stored in the plan. ``computed`` names the weights that are too
    large to store like that: the converter has to compute them again at load time.
    ``meta`` is free for the caller's own JSON.
    """

    def __init__(self, weights, files, meta=None, token=None, reader=None, computed=()):
        super().__init__(
            (name, array.settle() if isinstance(array, Canvas) else array)
            for name, array in weights.items()
        )
        self.computed = list(computed)
        self.files = list(files)
        self.meta = dict(meta or {})
        self.reader = reader or Reader(token)
        for array in self.values():
            if isinstance(array, TracedArray):
                array._reader = self.read

    def __repr__(self):
        extra = f" + {len(self.computed)} computed" if self.computed else ""
        return (
            f"Plan({len(self)}{extra} weights, {self.nbytes / 1e9:.2f} GB, "
            f"from {len(self.files)} files)"
        )

    @property
    def nbytes(self):
        return sum(array.nbytes for array in self.values())

    @property
    def constants(self):
        """Names of the weights stored in the plan itself."""
        return [n for n, a in self.items() if not isinstance(a, TracedArray)]

    def read(self, array):
        """Values of a traced array of this plan, fetching only the bytes it needs."""
        return read_array(array, self.files, self.reader)

    def load(self, sink=None, **kwargs):
        """Stream every weight into ``sink``; see ``engine.load``.

        Without a sink, returns ``{name: np.ndarray}``. ``computed`` weights are not
        part of it.
        """
        if sink is not None:
            return load(self, self.files, sink, self.reader, **kwargs)
        sink = ArraySink()
        load(self, self.files, sink, self.reader, **kwargs)
        return {name: sink.arrays[name] for name in self}

    def shard(self, slices):
        """A plan for part of the model.

        ``slices`` maps names to an index, e.g. ``{"kernel": np.s_[:, 512:1024]}``.
        Only the named weights are kept, and only their bytes are fetched, so each
        device of a tensor-parallel model can load its own share.
        """
        part = {name: self[name][index] for name, index in slices.items()}
        return Plan(part, self.files, self.meta, reader=self.reader)

    # Saving

    def save(self, path):
        """Write the plan to ``path``. The file is a zip of JSON and ``.npy``."""
        columns = {name: [] for name in _COLUMNS}
        tensors, dtypes, ops, names, codes = {}, {}, {}, [], {}
        weights, constants = [], {}

        def number(tensor):
            """The row of ``tensor`` in the table, added on first use."""
            if tensor is None:
                return -1
            if tensor not in tensors:
                scale = number(tensor.code.scale if tensor.code else None)
                tensors[tensor] = len(tensors)
                names.append(tensor.name)
                if tensor.code:
                    code = tensor.code
                    codes[tensors[tensor]] = [code.scheme, *code.block]
                dtype = dtypes.setdefault(tensor.dtype.name, len(dtypes))
                columns["tensor_file"].append(tensor.file)
                columns["tensor_offset"].append(tensor.offset)
                columns["tensor_dtype"].append(dtype)
                columns["tensor_ndim"].append(len(tensor.shape))
                columns["tensor_shape"].extend(tensor.shape)
                columns["tensor_scale"].append(scale)
            return tensors[tensor]

        for name, array in self.items():
            weights.append([name, list(array.shape), array.dtype.name])
            if not isinstance(array, TracedArray):
                constants[str(len(weights) - 1)] = array
                columns["weight_pieces"].append(-1)
                continue
            columns["weight_pieces"].append(len(array.pieces))
            for piece in array.pieces:
                columns["piece_tensor"].append(number(piece.tensor))
                columns["piece_offset"].append(piece.offset)
                columns["piece_ops"].append(ops.setdefault(piece.ops, len(ops)))
                columns["piece_start"].extend(piece.start)
                columns["piece_shape"].extend(piece.shape)
                columns["piece_strides"].extend(piece.strides)
        document = {
            "format": FORMAT,
            "files": [[f.uri, f.size, f.etag] for f in self.files],
            "weights": weights,
            "tensors": names,
            "dtypes": list(dtypes),
            "ops": list(ops),
            "codes": codes,
            "computed": self.computed,
            "meta": self.meta,
        }
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("plan.json", json.dumps(document, separators=(",", ":")))
            for name, dtype in _COLUMNS.items():
                _write_array(archive, name, np.asarray(columns[name], dtype))
            for name, array in constants.items():
                raw = np.ascontiguousarray(array).reshape(-1).view("uint8")
                _write_array(archive, f"constant_{name}", raw)

    @classmethod
    def open(cls, path, token=None):
        """Read a plan written by :meth:`save`. Nothing in the file is executed, and
        every address in it is checked."""
        with zipfile.ZipFile(path) as archive:
            document = json.loads(archive.read("plan.json"))
            if document.get("format") != FORMAT:
                raise ValueError(
                    f"{path} has format {document.get('format')!r}; this version of "
                    f"zeroload reads {FORMAT!r}."
                )
            columns = {name: _read_array(archive, name).tolist() for name in _COLUMNS}
            weights = _decode(document, columns, archive)
        files = [SourceFile(*file) for file in document["files"]]
        computed = document["computed"]
        plan = cls(weights, files, document["meta"], token, computed=computed)
        plan.validate()
        return plan

    def validate(self):
        """Raise ``ValueError`` unless every weight is covered exactly once and every
        address lies inside its file."""
        for name, array in self.items():
            if not isinstance(array, TracedArray):
                continue
            for piece in array.pieces:
                _check_piece(name, array, piece, self.files)
            if array.size and not covers(
                [(p.start, p.shape) for p in array.pieces],
                (0,) * array.ndim,
                array.shape,
            ):
                raise ValueError(f"{name}: its pieces do not cover it exactly once.")


def _write_array(archive, name, array):
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    archive.writestr(f"{name}.npy", buffer.getvalue())


def _read_array(archive, name):
    return np.load(io.BytesIO(archive.read(f"{name}.npy")), allow_pickle=False)


def _decode(document, columns, archive):
    dtypes = [as_dtype(name) for name in document["dtypes"]]
    ops = [tuple(_freeze(op) for op in chain) for chain in document["ops"]]
    shapes = _Cursor(columns["tensor_shape"])
    tensors = []
    for index, (name, file, offset, dtype, ndim, scale) in enumerate(
        zip(
            document["tensors"],
            columns["tensor_file"],
            columns["tensor_offset"],
            columns["tensor_dtype"],
            columns["tensor_ndim"],
            columns["tensor_scale"],
            strict=True,
        )
    ):
        code = None
        if scale >= 0:
            scheme, *block = document["codes"][str(index)]
            code = Code(scheme, tensors[scale], tuple(block))
        shape = shapes.take(ndim)
        tensors.append(Tensor(name, file, offset, shape, dtypes[dtype], code))
    rows = zip(
        columns["piece_tensor"],
        columns["piece_offset"],
        columns["piece_ops"],
        strict=True,
    )
    start = _Cursor(columns["piece_start"])
    shape = _Cursor(columns["piece_shape"])
    strides = _Cursor(columns["piece_strides"])
    weights = {}
    for index, ((name, dims, dtype), count) in enumerate(
        zip(document["weights"], columns["weight_pieces"], strict=True)
    ):
        dims, dtype = tuple(dims), as_dtype(dtype)
        if count < 0:
            raw = _read_array(archive, f"constant_{index}")
            weights[name] = raw.view(dtype).reshape(dims)
            continue
        pieces = []
        for _ in range(count):
            tensor, offset, chain = next(rows)
            n = len(dims)
            box = start.take(n), shape.take(n)
            pieces.append(
                Piece(*box, tensors[tensor], offset, strides.take(n), ops[chain])
            )
        weights[name] = TracedArray(dims, dtype, pieces)
    return weights


class _Cursor:
    def __init__(self, values):
        self.values, self.at = values, 0

    def take(self, count):
        self.at += count
        return tuple(self.values[self.at - count : self.at])


def _freeze(value):
    return tuple(_freeze(v) for v in value) if isinstance(value, list) else value


def _check_piece(name, array, piece, files):
    tensor = piece.tensor
    low = high = piece.offset
    for n, stride in zip(piece.shape, piece.strides):
        low += min(0, stride * (n - 1))
        high += max(0, stride * (n - 1))
    inside = (
        _in_file(tensor, files)
        and all(n > 0 for n in piece.shape)
        and 0 <= low
        and high < math.prod(tensor.shape)
    )
    if not inside:
        raise ValueError(f"{name}: a piece points outside {tensor.name}.")
    if piece.ops:
        with np.errstate(all="ignore"):
            dtype = apply_ops(np.ones(1, tensor.dtype), piece.ops).dtype
    else:
        dtype = tensor.dtype
    if dtype != array.dtype:
        raise ValueError(f"{name}: a piece is {dtype}, the weight is {array.dtype}.")


def _in_file(tensor, files):
    if tensor.code and not (
        _in_file(tensor.code.scale, files) and tensor.code.fits(tensor.shape)
    ):
        return False
    return (
        0 <= tensor.file < len(files)
        and 0 <= tensor.offset
        and tensor.offset + tensor.size <= files[tensor.file].size
    )
