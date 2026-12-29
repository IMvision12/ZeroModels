import itertools

import numpy as np
import pytest

from zeromodels.conversion.zeroload import kernels as K


@pytest.mark.parametrize("size", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "shape", [(1,), (7,), (67, 131), (130, 9), (3, 65, 70), (5, 4, 3, 9)]
)
def test_copy_matches_numpy_for_every_permutation(size, shape):
    rng = np.random.default_rng(0)
    src = rng.integers(0, 256, (*shape, size), "uint8").copy().view(f"u{size}")[..., 0]
    src = np.ascontiguousarray(src)
    for perm in itertools.permutations(range(len(shape))):
        view = src.transpose(perm)
        want = np.ascontiguousarray(view)
        got = np.zeros_like(want)
        K.copy(
            got.view("uint8").reshape(-1),
            0,
            src.view("uint8").reshape(-1),
            0,
            view.shape,
            got.strides,
            view.strides,
            size,
        )
        assert np.array_equal(got, want)


def test_copy_leaves_bytes_outside_the_box_alone():
    src = np.arange(12, dtype="uint16").reshape(3, 4)
    dst = np.full((6, 8), 999, "uint16")
    want = dst.copy()
    want[1:5, 2:5] = src.T
    K.copy(
        dst.view("uint8").reshape(-1),
        1 * 16 + 2 * 2,
        src.view("uint8").reshape(-1),
        0,
        (4, 3),
        dst.strides,
        src.T.strides,
        2,
    )
    assert np.array_equal(dst, want)


def test_copy_negative_source_stride():
    src = np.arange(20, dtype="uint32").reshape(4, 5)
    view = src[::-1, ::-2]
    got = np.zeros(view.shape, "uint32")
    K.copy(
        got.view("uint8").reshape(-1),
        0,
        src.view("uint8").reshape(-1),
        3 * 20 + 4 * 4,
        view.shape,
        got.strides,
        view.strides,
        4,
    )
    assert np.array_equal(got, view)
