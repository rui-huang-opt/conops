"""Numerical and payload checks for the public ConOps transform API."""

import numpy as np
import pytest
from numpy.typing import NDArray

from conops.transform import (
    BlockUniformQuantize,
    DitheredQuantize,
    FixedUniformQuantize,
    GaussianNoise,
    Identity,
    LaplaceNoise,
    RandomK,
    SignQuantize,
    StochasticQuantize,
    TopK,
    Transform,
    TruncatedLaplaceNoise,
    UniformQuantize,
)


def roundtrip(transform: Transform, x: NDArray) -> tuple[NDArray, bytes]:
    """Compare local and remote reconstruction of one encoding."""
    original = x.copy()
    meta, payload = transform.encode(x)
    data = payload.tobytes()
    local = transform.decode(meta, memoryview(data))
    remote = transform.decode(meta, data)

    np.testing.assert_array_equal(x, original, strict=True)
    assert local.shape == x.shape
    assert local.dtype == x.dtype
    np.testing.assert_array_equal(local, remote, strict=True)
    return local, data


def test_identity() -> None:
    x = np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::2]
    actual, _ = roundtrip(Identity(), x)
    np.testing.assert_array_equal(actual, x)


@pytest.mark.parametrize("bits", [4, 8, 16, 32])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_uniform_quantize(
    bits: int, dtype: type[np.float32] | type[np.float64]
) -> None:
    x = np.array([[-1.0, -0.37, 0.0], [0.12, 0.84, 1.0]], dtype=dtype)
    actual, data = roundtrip(UniformQuantize(bits=bits), x)

    assert len(data) == (x.size * bits + 7) // 8

    qmax = (1 << (bits - 1)) - 1
    tol = 0.5 / qmax + float(np.finfo(dtype).eps)

    np.testing.assert_allclose(actual, x, rtol=0.0, atol=tol)
    assert actual[0, 0] == -1.0
    assert actual[-1, -1] == 1.0


@pytest.mark.parametrize(
    "x",
    [np.array(-3.0), np.empty((0, 3)), np.zeros((2, 3))],
    ids=["scalar", "empty", "zeros"],
)
def test_uniform_edge_cases(x: NDArray) -> None:
    actual, data = roundtrip(UniformQuantize(bits=4), x)
    np.testing.assert_array_equal(actual, x)
    assert len(data) == (x.size + 1) // 2


def test_int4_packing() -> None:
    # The first code occupies the low nibble. The final high nibble is zero.
    x = np.array([-7, 7, -1], dtype=np.float32)
    actual, data = roundtrip(UniformQuantize(bits=4), x)
    assert data == b"\x79\x0f"
    np.testing.assert_array_equal(actual, x)


def test_block_uniform_quantize() -> None:
    # Scales are 1 and 10. The second byte straddles the block boundary.
    x = np.array([-7, 2.2, 7, -70, 32], dtype=np.float32)
    actual, data = roundtrip(BlockUniformQuantize(block_size=3, bits=4), x)
    assert data == b"\x29\x97\x03"
    np.testing.assert_array_equal(actual, [-7, 2, 7, -70, 30])


def test_fixed_quantize() -> None:
    q = FixedUniformQuantize(step=0.25, bits=4)
    x = np.array([-1.75, -0.2, 0.42, 1.75])
    actual, _ = roundtrip(q, x)
    np.testing.assert_array_equal(actual, [-1.75, -0.25, 0.5, 1.75])

    with pytest.raises(OverflowError):
        q.encode(np.array([2.0]))


def test_stochastic_quantize() -> None:
    # Unit scale makes both allowed outcomes exact for every coordinate.
    x = np.array([-7.0, -2.3, 0.25, 4.7, 7.0])
    actual, _ = roundtrip(StochasticQuantize(bits=4), x)
    assert np.all((actual == np.floor(x)) | (actual == np.ceil(x)))


def test_dithered_quantize() -> None:
    x = np.linspace(-1, 1, 17)
    step = 0.25
    actual, _ = roundtrip(DitheredQuantize(step=step, bits=4), x)
    np.testing.assert_allclose(actual, x, rtol=0, atol=step / 2 + 1e-15)


def test_sign_quantize() -> None:
    x = np.array([-2, 0, 2, -2, -2, 2, -2, 2, 4], dtype=np.float32)
    actual, data = roundtrip(SignQuantize(), x)
    assert data == b"\xa6\x01"
    np.testing.assert_array_equal(actual, [-2, 2, 2, -2, -2, 2, -2, 2, 2])


def test_top_k() -> None:
    x = np.array([[1, -9, 2], [8, -3, 4]], dtype=np.float32)
    actual, _ = roundtrip(TopK(ratio=0.25), x)
    np.testing.assert_array_equal(actual, [[0, -9, 0], [8, 0, 0]])


def test_random_k() -> None:
    x = np.arange(1, 9, dtype=np.float32)
    plain, _ = roundtrip(RandomK(k=2, seed=42), x)
    scaled, _ = roundtrip(RandomK(k=2, unbiased=True, seed=42), x)

    selected = plain != 0
    assert selected.sum() == 2
    np.testing.assert_array_equal(plain[selected], x[selected])
    np.testing.assert_array_equal(scaled, plain * 4)


@pytest.mark.parametrize("noise", [LaplaceNoise, GaussianNoise])
def test_noise(noise: type[LaplaceNoise] | type[GaussianNoise]) -> None:
    x = np.ones((2, 4), dtype=np.float32)
    first, _ = roundtrip(noise(seed=42), x)
    second, _ = roundtrip(noise(seed=42), x)
    np.testing.assert_array_equal(first, second)
    assert np.any(first != x)


def test_truncated_laplace_noise() -> None:
    x = np.full(32, 10.0)
    noise = TruncatedLaplaceNoise(low=-0.25, high=0.5, seed=42)
    actual, _ = roundtrip(noise, x)
    assert np.all((-0.25 <= actual - x) & (actual - x <= 0.5))
