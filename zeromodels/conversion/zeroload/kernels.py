"""Strided copies between flat byte buffers, and the dtypes they carry."""

import ml_dtypes
import numpy as np

# safetensors dtype name -> numpy dtype.
DTYPES = {
    "BOOL": np.dtype("bool"),
    "U8": np.dtype("uint8"),
    "I8": np.dtype("int8"),
    "U16": np.dtype("uint16"),
    "I16": np.dtype("int16"),
    "U32": np.dtype("uint32"),
    "I32": np.dtype("int32"),
    "U64": np.dtype("uint64"),
    "I64": np.dtype("int64"),
    "F16": np.dtype("float16"),
    "BF16": np.dtype(ml_dtypes.bfloat16),
    "F32": np.dtype("float32"),
    "F64": np.dtype("float64"),
    "F8_E4M3": np.dtype(ml_dtypes.float8_e4m3fn),
    "F8_E5M2": np.dtype(ml_dtypes.float8_e5m2),
    "F8_E8M0": np.dtype(ml_dtypes.float8_e8m0fnu),
}
_BY_NAME = {dtype.name: dtype for dtype in DTYPES.values()}
_RAW = {1: "u1", 2: "u2", 4: "u4", 8: "u8"}

# numpy's own functions: `trace.tracing` replaces them in numpy for a while.
empty, zeros = np.empty, np.zeros

# Block of a transpose, in items along the destination's outer and inner axis. Large
# enough that numpy drops the GIL for each block, small enough to stay in cache.
_OUTER, _INNER = 256, 64


def as_dtype(value):
    """``np.dtype`` from a dtype, scalar type or name, including ``"bfloat16"``."""
    if isinstance(value, str) and value in _BY_NAME:
        return _BY_NAME[value]
    return np.dtype(value)


def simplify(shape, dst_strides, src_strides):
    """Equivalent box with no length-1 axes, ordered by destination stride, and with
    axes that are contiguous on both sides merged."""
    axes = [a for a in zip(shape, dst_strides, src_strides) if a[0] != 1]
    axes.sort(key=lambda axis: -axis[1])
    out = []
    for n, d, s in axes:
        if out and out[-1][1] == d * n and out[-1][2] == s * n:
            out[-1] = (out[-1][0] * n, d, s)
        else:
            out.append((n, d, s))
    return out


def copy(dst, dst_offset, src, src_offset, shape, dst_strides, src_strides, size):
    """Copy a strided box of ``size``-byte items between two flat uint8 arrays.

    Offsets and strides are in bytes. Source strides may be negative.

    A transpose is the hard case: a torch ``Linear`` is ``(out, in)`` and a Keras
    ``Dense`` is ``(in, out)``, so a straight copy misses the cache on every item.
    Going block by block is over ten times faster on a 4096 x 4096 kernel.
    """
    axes = simplify(shape, dst_strides, src_strides)
    n, d, s = zip(*axes) if axes else ((), (), ())
    out = np.ndarray(n, _RAW[size], dst, dst_offset, d)
    data = np.ndarray(n, _RAW[size], src, src_offset, s)
    across = next((i for i, step in enumerate(s) if step == size), None)
    if across is None or across == len(axes) - 1 or d[-1] != size:
        out[...] = data
        return
    out, data = np.moveaxis(out, across, -2), np.moveaxis(data, across, -2)
    for i in range(0, out.shape[-2], _OUTER):
        for j in range(0, out.shape[-1], _INNER):
            block = (..., slice(i, i + _OUTER), slice(j, j + _INNER))
            out[block] = data[block]
