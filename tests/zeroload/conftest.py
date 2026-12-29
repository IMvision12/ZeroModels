import json
import struct

import numpy as np
import pytest

from zeromodels.conversion.zeroload.kernels import DTYPES

NAMES = {dtype: name for name, dtype in DTYPES.items()}


def write_safetensors(path, tensors):
    """Write ``{name: array}`` in the given order; returns ``path``."""
    header, offset = {}, 0
    for name, array in tensors.items():
        header[name] = {
            "dtype": NAMES[array.dtype],
            "shape": list(array.shape),
            "data_offsets": [offset, offset + array.nbytes],
        }
        offset += array.nbytes
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)  # as the safetensors library does
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        for array in tensors.values():
            f.write(np.ascontiguousarray(array).tobytes())
    return path


def same(a, b):
    """Equal dtype, shape and bytes."""
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@pytest.fixture
def rng():
    return np.random.default_rng(0)
