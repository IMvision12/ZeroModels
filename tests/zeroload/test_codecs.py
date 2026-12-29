import json

import ml_dtypes
import numpy as np
import pytest

from zeromodels.conversion.zeroload import ArraySink, Checkpoint, Plan, engine
from zeromodels.conversion.zeroload.codecs import FORMATS, Code
from zeromodels.conversion.zeroload.trace import Tensor

BLOCK, GROUP = 128, 32

E8M0 = ml_dtypes.float8_e8m0fnu
E4M3 = ml_dtypes.float8_e4m3fn


def fp8(rng, shape, scale_dtype):
    """Random FP8 bytes with block scales, and the values they stand for."""
    raw = rng.integers(0, 256, shape, "uint8")
    raw[(raw & 0x7F) == 0x7F] = 0  # NaN
    grid = tuple(-(-n // BLOCK) for n in shape)
    scale = (2.0 ** rng.integers(-12, 3, grid)).astype("float32")
    if scale_dtype == np.float32:
        scale *= rng.uniform(1, 2, grid).astype("float32")
    big = np.kron(scale, np.ones((BLOCK, BLOCK), "float32"))[: shape[0], : shape[1]]
    values = raw.view(E4M3).astype("float32") * big
    return raw.view(E4M3), scale.astype(scale_dtype), values


def mxfp4(rng, shape):
    """The same for MXFP4, decoded one value at a time straight from the definition."""
    rows, cols = shape
    codes = rng.integers(0, 16, shape, "uint8")
    scale = (2.0 ** rng.integers(-12, 3, (rows, cols // GROUP))).astype("float32")
    values = np.empty(shape, "float32")
    for i in range(rows):
        for j in range(cols):
            sign, exponent, mantissa = (
                codes[i, j] >> 3,
                codes[i, j] >> 1 & 3,
                codes[i, j] & 1,
            )
            number = (
                mantissa * 0.5
                if exponent == 0
                else 2.0 ** (exponent - 1) * (1 + mantissa / 2)
            )
            values[i, j] = (-1.0) ** sign * number * scale[i, j // GROUP]
    packed = codes[:, 0::2] | codes[:, 1::2] << 4
    return packed.view("int8"), scale.astype(E8M0), values


@pytest.fixture
def model(tmp_path):
    from tests.zeroload.conftest import write_safetensors

    rng = np.random.default_rng(0)
    stored, real = {}, {}
    for name, shape in {"big": (300, 270), "small": (40, 50), "wide": (3, 700)}.items():
        stored[f"{name}.weight"], stored[f"{name}.scale"], real[f"{name}.weight"] = fp8(
            rng, shape, E8M0
        )
    raw, scale, real["v3.weight"] = fp8(rng, (260, 130), np.float32)
    stored["v3.weight"], stored["v3.weight_scale_inv"] = raw, scale
    for e in range(4):
        name = f"experts.{e}"
        stored[f"{name}.weight"], stored[f"{name}.scale"], real[f"{name}.weight"] = (
            mxfp4(rng, (24, 96))
        )
    stored["plain.weight"] = real["plain.weight"] = rng.integers(
        -100, 100, (8, 8), "int8"
    )
    path = tmp_path / "model.safetensors"
    write_safetensors(path, stored)
    return path, real


def programs(c):
    experts = [c[f"experts.{e}.weight"] for e in range(4)]
    return {
        "all": np.stack(experts).astype("float32"),
        "transposed": np.stack([np.transpose(x) for x in experts]).astype(
            ml_dtypes.bfloat16
        ),
        "odd": experts[1][3:20, 5:90:7].astype("float32"),
        "backwards": experts[2][::-1, ::-1].astype("float32") * 3,
        "big": c["big.weight"].T.astype("float32"),
        "part": c["big.weight"][100:290, 77:269].astype("float32"),
        "small": c["small.weight"].astype(ml_dtypes.bfloat16),
        "wide": c["wide.weight"].astype("float32"),
        "v3": c["v3.weight"],
        "v3_part": c["v3.weight"][127:131, 126:130].astype("float16"),
        "plain": c["plain.weight"],
    }


@pytest.mark.parametrize("tile", [50, 777, 1 << 21])
def test_values_are_decoded_in_place(model, tmp_path, monkeypatch, tile):
    monkeypatch.setattr(engine, "TILE", tile)
    monkeypatch.setattr(engine, "TASK", tile * 3)
    path, real = model
    plan = Checkpoint(path).compile(programs)
    plan.save(tmp_path / "m.zmap")
    for plan in (plan, Plan.open(tmp_path / "m.zmap")):
        sink = ArraySink()
        plan.load(sink, workers=4)
        with np.errstate(over="ignore"):
            expected = programs(real)
        for name, value in expected.items():
            got = sink.arrays[name]
            assert got.dtype == value.dtype and got.shape == value.shape
            np.testing.assert_array_equal(got, value, err_msg=name)


def test_dtypes_and_names(model):
    checkpoint = Checkpoint(model[0])
    assert checkpoint["big.weight"].dtype == ml_dtypes.bfloat16  # exact
    assert checkpoint["v3.weight"].dtype == np.float32
    assert checkpoint["experts.0.weight"].shape == (24, 96)
    assert checkpoint["plain.weight"].dtype == np.int8
    assert not [name for name in checkpoint if "scale" in name]


def test_raw_shows_what_is_stored(model):
    checkpoint = Checkpoint(model[0], raw=True)
    assert checkpoint["experts.0.weight"].shape == (24, 48)
    assert checkpoint["experts.0.scale"].dtype == E8M0


def test_bfloat16_holds_every_coded_value():
    values = np.arange(256, dtype="uint8").view(E4M3).astype("float32")
    for power in (-60, 0, 60):
        scaled = values * 2.0**power
        np.testing.assert_array_equal(
            scaled.astype(ml_dtypes.bfloat16).astype("float32"), scaled
        )


def quantized(rng, shape, grid, bits):
    """Integers with float scales, as compressed-tensors stores them."""
    low = -(2 ** (bits - 1))
    items = rng.integers(low, -low, shape, "int8")
    scale = rng.uniform(1e-3, 1e-1, grid).astype("float32")
    block = [n // g for n, g in zip(shape, grid)]
    return (
        items,
        scale,
        items.astype("float32") * np.kron(scale, np.ones(block, "float32")),
    )


def pack_int4(items):
    """32-bit words of eight items, first item in the low bits, stored with 8 added."""
    words = (items + 8).astype("uint32").reshape(len(items), -1, 8)
    return np.sum(words << (4 * np.arange(8, dtype="uint32")), -1, "uint32").view(
        "int32"
    )


PACKED = {
    "text_config": {
        "quantization_config": {
            "format": "pack-quantized",
            "config_groups": {"group_0": {"weights": {"num_bits": 4}}},
        }
    }
}


@pytest.fixture
def compressed(tmp_path):
    """One weight per layout of scales: per tensor, per row, per group."""
    rng = np.random.default_rng(1)
    stored, real = {}, {}
    for name, grid in {"tensor": (1, 1), "row": (48, 1), "group": (48, 4)}.items():
        items, scale, real[f"{name}8.weight"] = quantized(rng, (48, 128), grid, 8)
        stored[f"{name}8.weight"] = items
        stored[f"{name}8.weight_scale"] = (
            scale.reshape(-1) if name == "tensor" else scale
        )
        items, scale, real[f"{name}4.weight"] = quantized(rng, (48, 128), grid, 4)
        stored[f"{name}4.weight_packed"] = pack_int4(items)
        stored[f"{name}4.weight_scale"] = scale
        stored[f"{name}4.weight_shape"] = np.array([48, 128])
    raw = rng.integers(0, 0x7F, (48, 128), "uint8").view(E4M3)
    scale = rng.uniform(1e-3, 1e-1, (48, 1)).astype("float32")
    stored["row_fp8.weight"], stored["row_fp8.weight_scale"] = raw, scale
    real["row_fp8.weight"] = raw.astype("float32") * scale
    # Not for this decoder: a zero point.
    stored["zero.weight"] = items = rng.integers(-9, 9, (4, 8), "int8")
    stored["zero.weight_scale"] = np.ones((4, 1), "float32")
    stored["zero.weight_zero_point"] = np.ones((4, 1), "int8")
    path = tmp_path / "model.safetensors"
    from tests.zeroload.conftest import write_safetensors

    write_safetensors(path, stored)
    (tmp_path / "config.json").write_text(json.dumps(PACKED))
    return tmp_path, real, stored


@pytest.mark.parametrize("tile", [60, 1000, 1 << 21])
def test_compressed_tensors(compressed, monkeypatch, tile):
    monkeypatch.setattr(engine, "TILE", tile)
    monkeypatch.setattr(engine, "TASK", tile * 4)
    folder, real, stored = compressed
    checkpoint = Checkpoint(folder)
    kept = {name for name in stored if name.startswith("zero.")}
    assert checkpoint.keys() == real.keys() | kept
    assert checkpoint.coded == set(real)
    for name, want in real.items():
        np.testing.assert_array_equal(np.asarray(checkpoint[name]), want, err_msg=name)
        got = np.asarray(checkpoint[name].T[5:77, 3:40])
        np.testing.assert_array_equal(got, want.T[5:77, 3:40], err_msg=name)


def test_packed_weights_need_a_config(compressed):
    """The number of bits is not in the file, so without a config it is not guessed."""
    checkpoint = Checkpoint(compressed[0] / "model.safetensors")
    assert "row4.weight_packed" in checkpoint and "row4.weight" not in checkpoint


@pytest.mark.parametrize("scheme,cols", [("fp8", 256), ("fp4", 512), ("int8", 256)])
def test_integer_scaling_equals_multiplication(scheme, cols):
    """Every stored byte with every scale, on the fast path and on the plain one."""
    raw = np.tile(np.arange(256, dtype="uint8"), 256)
    exponents = np.arange(256, dtype="uint8")[:, None]
    for low, high in ((24, 231), (0, 254)):
        scale = np.clip(exponents, low, high).view(E8M0)
        code = Code(scheme, Tensor("s", 0, 0, scale.shape, scale.dtype), (1, cols))
        assert code.exact and code.fits((256, cols))
        got = code.decode(raw, 0, (256, cols), scale, np.dtype(ml_dtypes.bfloat16))
        table = FORMATS[scheme].values.astype("float64")
        want = table[raw].reshape(256, cols) * scale.astype("float64")
        with np.errstate(over="ignore", under="ignore"):
            want = want.astype("float32").astype(ml_dtypes.bfloat16)
        got = got.reshape(256, cols).astype("float32")
        np.testing.assert_array_equal(got, want.astype("float32"))
