"""Compressed weights that a checkpoint stores next to a table of scales.

Every format of 8 bits or fewer is the same thing: a stored item is an index into a
small table of values, and a block of items shares one scale.

    value = TABLE[item] * scale[block]

So there is one decoder. A format is a table (:data:`FORMATS`) and a rule that finds the
weight and its scales in a checkpoint (:func:`find_codes`). A coded tensor looks like an
ordinary float tensor to a converter; it is decoded a chunk at a time, on the way to its
place.

When the scales are powers of two the result is exact in bfloat16, and scaling is an
integer addition to the exponent bits instead of a float multiplication.
"""

from dataclasses import dataclass, replace

import ml_dtypes
import numpy as np

from zeromodels.conversion.zeroload.kernels import DTYPES

_E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6]


@dataclass(frozen=True, eq=False)
class Format:
    """``table[i]`` is the value of a stored item ``i`` of ``bits`` bits. Items smaller
    than a byte are packed with the first one in the low bits."""

    bits: int
    table: np.ndarray

    def __post_init__(self):
        """Tables indexed by a whole byte: a byte of 4-bit items gives two values."""
        per_byte = 8 // self.bits
        byte = np.arange(256)[:, None] >> (self.bits * np.arange(per_byte))
        values = self.table.astype("float32")[byte & (len(self.table) - 1)]
        short = values.astype(ml_dtypes.bfloat16)
        special = (values == 0) | ~np.isfinite(values)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "short", short.view("uint16"))
        object.__setattr__(self, "special", special)


FORMATS = {
    "fp8": Format(8, np.arange(256, dtype="uint8").view(ml_dtypes.float8_e4m3fn)),
    "int8": Format(8, np.arange(256, dtype="uint8").view("int8")),
    "fp4": Format(4, np.array(_E2M1 + [-x for x in _E2M1], "float32")),
    "int4": Format(4, np.arange(16) - 8),  # stored with 8 added
}

# Scale exponents (of E8M0, bias 127) for which no format above leaves bfloat16's normal
# range, so that adding to the exponent bits is safe.
_SAFE_EXPONENTS = range(24, 232)


@dataclass(frozen=True)
class Code:
    """How a tensor is stored: the format, its ``scale`` tensor, and the ``(rows, cols)``
    of the block that shares one scale."""

    scheme: str
    scale: object
    block: tuple

    @property
    def bits(self):
        return FORMATS[self.scheme].bits

    @property
    def exact(self):
        """Whether the scales are powers of two."""
        return self.scale.dtype == DTYPES["F8_E8M0"]

    def fits(self, shape):
        """Whether ``scale`` has one entry per block of a tensor of ``shape``."""
        if self.scheme not in FORMATS or len(shape) != 2 or min(self.block) < 1:
            return False
        if shape[1] * self.bits % 8:
            return False
        return _grid(self.scale.shape) == _blocks(shape, self.block)

    def decode(self, raw, first, shape, scale, dtype):
        """Items ``first``, ``first + 1``, ... of a tensor from their bytes ``raw``.

        ``scale`` holds the values of the whole scale tensor.
        """
        form = FORMATS[self.scheme]
        scale = scale.reshape(_grid(scale.shape))
        if self.exact and dtype == DTYPES["BF16"]:
            exponent = scale.view("uint8")
            low, high = int(exponent.min()), int(exponent.max())
            if low in _SAFE_EXPONENTS and high in _SAFE_EXPONENTS:
                values = np.take(form.short, raw, axis=0).reshape(-1)
                special = np.flatnonzero(np.take(form.special, raw, axis=0))
                kept = values[special]
                shift = (exponent.astype("int16") - 127).astype("uint16") << 7
                self._scale(values, first, shape[1], shift, np.add)
                values[special] = kept  # zero and NaN have no exponent to add to
                return values.view(DTYPES["BF16"])
        values = np.take(form.values, raw, axis=0).reshape(-1)
        self._scale(values, first, shape[1], scale.astype("float32"), np.multiply)
        return values.astype(dtype)

    def _scale(self, values, first, cols, scale, combine):
        """``values = combine(values, scale of their block)``, in place."""
        block_rows, block_cols = self.block
        if block_rows == 1 and cols % block_cols == 0:
            # The scales are in the same order as the items.
            last = (first + len(values) - 1) // block_cols
            factor = scale.reshape(-1)[first // block_cols : last + 1]
            factor = np.repeat(factor, block_cols)[first % block_cols :]
            combine(values, factor[: len(values)], out=values)
            return
        done = 0
        while done < len(values):
            row, col = divmod(first + done, cols)
            # As many whole rows as share a row of scales, or the rest of this row.
            rows = min(block_rows - row % block_rows, (len(values) - done) // cols)
            factor = np.repeat(scale[row // block_rows], block_cols)[:cols]
            if col or not rows:
                part = values[done : done + cols - col]
                factor = factor[col : col + len(part)]
            else:
                part = values[done : done + rows * cols].reshape(rows, cols)
            combine(part, factor, out=part)
            done += part.size


def _grid(shape):
    """The 2-D shape of a scale tensor. One scale may be stored without axes, and one
    per row without the second axis."""
    if len(shape) == 2:
        return tuple(shape)
    return (shape[0] if shape else 1, 1) if len(shape) < 2 else (0, 0)


def _blocks(shape, block):
    return tuple(-(-n // size) for n, size in zip(shape, block))


def find_codes(tensors, config=None):
    """``{weight name: (tensor, code, names it replaces)}`` for the coded weights in
    ``{name: Tensor}``.

    A weight is taken for coded only when its dtype, its name and the exact shape of the
    scale tensor beside it all agree, so an ordinary int8 weight is left alone. So is
    anything with a zero point.
    """
    packed_bits = _packed_bits(config)
    found = {}
    for name, tensor in tensors.items():
        stem, _, leaf = name.rpartition(".")
        if len(tensor.shape) != 2 or f"{stem}.weight_zero_point" in tensors:
            continue
        rows, cols = tensor.shape
        options = []
        if leaf == "weight" and tensor.dtype == DTYPES["F8_E4M3"]:
            # DeepSeek: blocks of 128 x 128. compressed-tensors: whole rows.
            for scale in (f"{stem}.scale", f"{stem}.weight_scale_inv"):
                options.append(("fp8", (rows, cols), scale, (128, 128)))
            options.append(("fp8", (rows, cols), f"{stem}.weight_scale", None))
        elif leaf == "weight" and tensor.dtype == DTYPES["I8"]:
            # DeepSeek-V4: two 4-bit floats per byte.
            options.append(("fp4", (rows, 2 * cols), f"{stem}.scale", (1, 32)))
            options.append(("int8", (rows, cols), f"{stem}.weight_scale", None))
        elif leaf == "weight_packed" and tensor.dtype == DTYPES["I32"]:
            if packed_bits == 4:
                options.append(("int4", (rows, 8 * cols), f"{stem}.weight_scale", None))
        for scheme, shape, scale_name, block in options:
            scale = tensors.get(scale_name)
            if scale is None or scale.dtype.kind not in "fV":
                continue
            if scheme == "fp4" and scale.dtype != DTYPES["F8_E8M0"]:
                continue
            code = Code(scheme, scale, block or _even_block(shape, scale.shape))
            if not code.fits(shape):
                continue
            hides = {name, scale_name, f"{stem}.weight_shape"} & tensors.keys()
            found[f"{stem}.weight"] = (decoded(tensor, shape, code), code, hides)
            break
    return found


def _even_block(shape, scale_shape):
    """The block size when the scales divide the tensor evenly, else one that never
    fits."""
    grid = _grid(scale_shape)
    if not all(grid) or any(n % g for n, g in zip(shape, grid)):
        return (0, 0)
    return tuple(n // g for n, g in zip(shape, grid))


def _packed_bits(config):
    """Bits per item of a compressed-tensors ``pack-quantized`` checkpoint."""
    if not isinstance(config, dict):
        return None
    quantization = config.get("quantization_config")
    if not isinstance(quantization, dict):
        nested = (_packed_bits(v) for v in config.values() if isinstance(v, dict))
        return next((bits for bits in nested if bits), None)
    groups = quantization.get("config_groups") or {}
    bits = {(group.get("weights") or {}).get("num_bits") for group in groups.values()}
    packed = quantization.get("format") == "pack-quantized"
    return bits.pop() if packed and len(bits) == 1 else None


def decoded(tensor, shape, code):
    """The view of a stored tensor that a converter sees."""
    # A power-of-two scale keeps the few mantissa bits, so bfloat16 is exact.
    dtype = DTYPES["BF16" if code.exact else "F32"]
    return replace(tensor, shape=tuple(shape), dtype=dtype, code=code)
