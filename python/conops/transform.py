import math
import secrets
from collections.abc import Callable
from numbers import Real
from typing import Protocol

import msgspec
import numpy as np
import numpy.random as npr
from numpy.typing import NDArray


class BasicMeta(msgspec.Struct, frozen=True):
    dtype: str
    shape: tuple[int, ...]


class QuantizeMeta(msgspec.Struct, frozen=True):
    source_dtype: str
    dtype: str
    shape: tuple[int, ...]
    scale: float


class BlockQuantizeMeta(msgspec.Struct, frozen=True):
    source_dtype: str
    dtype: str
    shape: tuple[int, ...]
    block_size: int
    scales: tuple[float, ...]


class FixedQuantizeMeta(msgspec.Struct, frozen=True):
    source_dtype: str
    dtype: str
    shape: tuple[int, ...]
    step: float


class DitheredQuantizeMeta(msgspec.Struct, frozen=True):
    source_dtype: str
    dtype: str
    shape: tuple[int, ...]
    step: float
    seed: int


class SignMeta(msgspec.Struct, frozen=True):
    source_dtype: str
    shape: tuple[int, ...]
    scale: float


class SparseMeta(msgspec.Struct, frozen=True):
    dtype: str
    shape: tuple[int, ...]
    count: int


class Transform(Protocol):
    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        """
        Encode the state into a payload with its data type.

        Args:
            state (NDArray): The state to encode.

        Returns:
            tuple[bytes, NDArray]: A tuple containing the meta data and the encoded payload.
        """
        ...

    def decode(self, meta_bytes: bytes, payload: bytes | memoryview) -> NDArray:
        """
        Decode the payload back into the original state using the meta data.

        Args:
            meta (bytes): The meta data.

            payload (bytes): The encoded payload.

        Returns:
            NDArray: The decoded state.
        """
        ...


def _encode_array(state: NDArray) -> tuple[bytes, NDArray]:
    meta = BasicMeta(dtype=state.dtype.str, shape=state.shape)
    return msgspec.msgpack.encode(meta), state


def _decode_array(meta_bytes: bytes, payload: bytes | memoryview) -> NDArray:
    meta = msgspec.msgpack.decode(meta_bytes, type=BasicMeta)
    return np.frombuffer(payload, dtype=np.dtype(meta.dtype)).reshape(meta.shape)


class Identity:
    """Preserve the original state without transformation."""

    encode = staticmethod(_encode_array)
    decode = staticmethod(_decode_array)


_INDEX_DTYPE = np.dtype("<u4")


def _sparse_params(
    k: int | None,
    ratio: float | None,
) -> tuple[int | None, float | None]:
    if (k is None) == (ratio is None):
        raise ValueError("Specify exactly one of k or ratio")

    if k is not None:
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
            raise TypeError("k must be an integer")
        if k < 1:
            raise ValueError("k must be positive")

    if ratio is not None:
        if isinstance(ratio, (bool, np.bool_)) or not isinstance(ratio, Real):
            raise TypeError("ratio must be a real number")
        ratio = float(ratio)

        if not 0 < ratio <= 1:
            raise ValueError("ratio must be in (0, 1]")

    return int(k) if k is not None else None, ratio


def _encode_sparse(
    state: NDArray,
    k: int | None,
    ratio: float | None,
    select: Callable[[NDArray, int], NDArray],
    *,
    unbiased: bool = False,
) -> tuple[bytes, NDArray]:
    """Select coordinates in C order and pack them into one byte array."""
    if state.dtype.kind not in "iuf":
        raise TypeError("Expected a real floating-point or integer array")
    if unbiased and state.dtype.kind != "f":
        raise TypeError("Unbiased RandomK requires a floating-point array")

    size = state.size
    if size > 2**32:
        raise ValueError("Array exceeds the uint32 index range")

    if k is not None:
        count = min(k, size)
    else:
        assert ratio is not None
        count = math.ceil(ratio * size)

    meta = SparseMeta(dtype=state.dtype.str, shape=state.shape, count=count)
    meta_bytes = msgspec.msgpack.encode(meta)
    flat = state.ravel()
    if count == size:
        # Full selection, including an empty array, needs no indices.
        return meta_bytes, flat.view(np.uint8)

    indices = select(flat, count)
    offset = count * _INDEX_DTYPE.itemsize
    payload = np.empty(offset + count * state.itemsize, dtype=np.uint8)
    payload[:offset].view(_INDEX_DTYPE)[:] = indices
    values = payload[offset:].view(state.dtype)
    values[:] = flat[indices]

    if unbiased:
        values *= np.float64(size / count)

    return meta_bytes, payload


def _decode_sparse(meta_bytes: bytes, payload: bytes | memoryview) -> NDArray:
    """Restore the original shape and dtype, filling omitted entries with zero."""
    meta = msgspec.msgpack.decode(meta_bytes, type=SparseMeta)
    dtype = np.dtype(meta.dtype)
    if dtype.kind not in "iuf" or any(dim < 0 for dim in meta.shape):
        raise ValueError("Invalid sparse dtype or shape")

    size = math.prod(meta.shape)
    count = meta.count
    if size > 2**32 or not 0 <= count <= size or (size > 0 and count == 0):
        raise ValueError("Invalid sparse element count")

    offset = 0 if count == size else count * _INDEX_DTYPE.itemsize
    if len(payload) != offset + count * dtype.itemsize:
        raise ValueError("Invalid sparse payload size")

    values = np.frombuffer(payload, dtype=dtype, count=count, offset=offset)
    if count == size:
        return values.reshape(meta.shape)

    indices = np.frombuffer(payload, dtype=_INDEX_DTYPE, count=count)
    result = np.zeros(size, dtype=dtype)
    result[indices] = values

    return result.reshape(meta.shape)


class TopK:
    """
    Keep the largest absolute values of a real array across all dimensions.

    Specify either a positive integer k or a keyword-only ratio in (0, 1].
    Keep min(k, size) or ceil(ratio * size) entries. Ties at the cutoff
    may be resolved in any order. Use finite inputs.

    Examples
    --------
    >>> top = TopK(k=100)
    >>> top = TopK(ratio=0.01)
    """

    def __init__(self, k: int | None = None, *, ratio: float | None = None) -> None:
        self.k, self.ratio = _sparse_params(k, ratio)

    @staticmethod
    def _select(flat: NDArray, count: int) -> NDArray:
        if flat.dtype.kind == "u":
            magnitude = flat
        elif flat.dtype.kind == "i":
            # The magnitude of the most negative integer needs an unsigned dtype.
            magnitude = np.abs(flat).view(f"u{flat.itemsize}")
        else:
            magnitude = np.abs(flat)

        return np.argpartition(magnitude, -count)[-count:]

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        return _encode_sparse(state, self.k, self.ratio, self._select)

    decode = staticmethod(_decode_sparse)


class RandomK:
    """
    Sample coordinates uniformly without replacement across all dimensions.

    Specify either a positive integer k or a keyword-only ratio in (0, 1].
    Keep min(k, size) or ceil(ratio * size) entries. By default, retain
    selected values unchanged. With unbiased=True, multiply them by
    size / count before transmission. Scaling requires floating-point input.

    Set seed for reproducible sampling and reuse the instance across calls.
    Only encoding draws random numbers. Decoding uses the transmitted indices.
    """

    def __init__(
        self,
        k: int | None = None,
        *,
        ratio: float | None = None,
        unbiased: bool = False,
        seed: int | None = None,
    ) -> None:
        self.k, self.ratio = _sparse_params(k, ratio)
        self.unbiased = unbiased
        self._rng = npr.default_rng(seed)

    def _select(self, flat: NDArray, count: int) -> NDArray:
        return self._rng.choice(flat.size, size=count, replace=False, shuffle=False)

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        return _encode_sparse(
            state,
            self.k,
            self.ratio,
            self._select,
            unbiased=self.unbiased,
        )

    decode = staticmethod(_decode_sparse)


# The dtype field on the wire contains a NumPy dtype string for byte-aligned
# integers. A distinct marker keeps old readers from treating INT4 as INT8.
_INT4 = "int4-lsb"
_QMeta = QuantizeMeta | BlockQuantizeMeta | FixedQuantizeMeta | DitheredQuantizeMeta


def _pack_int4(q: NDArray) -> NDArray[np.uint8]:
    """Pack signed codes in C order, even indices in the low nibble."""
    flat = q.ravel().view(np.uint8)
    packed: NDArray[np.uint8] = np.empty((flat.size + 1) // 2, dtype=np.uint8)
    np.bitwise_and(flat[::2], 0x0F, out=packed)
    high = flat[1::2]
    np.bitwise_or(packed[: high.size], high << np.uint8(4), out=packed[: high.size])

    return packed


def _unpack_int4(payload: bytes | memoryview, size: int) -> NDArray[np.int8]:
    packed = np.frombuffer(payload, dtype=np.int8)
    if packed.size != (size + 1) // 2:
        raise ValueError("Invalid INT4 payload length")

    # Right shifts of signed bytes extend the sign of each nibble.
    values = np.empty(size, dtype=np.int8)
    values[::2] = (packed << 4) >> 4
    values[1::2] = packed[: size // 2] >> 4

    return values


def _decode_quantized(meta: _QMeta, payload: bytes | memoryview) -> NDArray:
    if any(dim < 0 for dim in meta.shape):
        raise ValueError("Invalid quantized shape")
    if meta.dtype == _INT4:
        values = _unpack_int4(payload, math.prod(meta.shape))
    else:
        dtype = np.dtype(meta.dtype)
        if dtype.kind != "i":
            raise ValueError("Expected signed integer codes")

        values = np.frombuffer(payload, dtype=dtype)

    return values.reshape(meta.shape)


def _quantization_params(bits: int) -> tuple[int, np.dtype, str]:
    if not isinstance(bits, (int, np.integer)):
        raise TypeError("bits must be an integer")

    if bits not in (4, 8, 16, 32):
        raise ValueError("bits must be 4, 8, 16 or 32")

    bits = int(bits)
    qmax = (1 << (bits - 1)) - 1
    dtype = np.dtype(f"int{max(8, bits)}")

    return qmax, dtype, _INT4 if bits == 4 else dtype.str


def _prepare_state(state: NDArray, bits: int) -> NDArray:
    if state.dtype.kind not in "iuf":
        raise TypeError("Expected a real floating-point or integer array")

    if state.dtype.kind in "iu" or bits == 32:
        return state.astype(np.float64, copy=False)

    if state.itemsize < 4:
        return state.astype(np.float32)

    return state


def _encode_quantized(
    meta: _QMeta,
    rounded: NDArray,
    dtype: np.dtype,
) -> tuple[bytes, NDArray]:
    codes = rounded.astype(dtype, copy=False)
    payload = _pack_int4(codes) if meta.dtype == _INT4 else codes

    return msgspec.msgpack.encode(meta), payload


def _dynamic_scale(values: NDArray, qmax: int) -> float:
    max_abs = float(np.max(np.abs(values))) if values.size else 0.0

    return max_abs / qmax if max_abs > 0 else 1.0


def _decode_uniform(meta_bytes: bytes, payload: bytes | memoryview) -> NDArray:
    meta = msgspec.msgpack.decode(meta_bytes, type=QuantizeMeta)
    codes = _decode_quantized(meta, payload)

    return np.asarray(codes * meta.scale, dtype=np.dtype(meta.source_dtype))


def _fixed_codes(values: NDArray, step: float, qmax: int) -> NDArray:
    rounded = np.asarray(values / step)
    np.round(rounded, out=rounded)

    if not np.all(np.abs(rounded) <= qmax):
        raise OverflowError("state exceeds the representable quantization range")

    return rounded


class UniformQuantize:
    """Round to the nearest symmetric level using one scale per array.

    Choose 4, 8 (default), 16 or 32 bits. The scale is max(abs(state))
    divided by 2**(bits - 1) - 1, or 1 for empty and all-zero arrays.
    INT4 uses levels -7 to 7 and packs two values per byte in C order.
    The final high nibble is zero for odd lengths.
    """

    def __init__(self, bits: int = 8) -> None:
        self._qmax, self._dtype, self._format = _quantization_params(bits)
        self.bits = int(bits)

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        values = _prepare_state(state, self.bits)
        scale = _dynamic_scale(values, self._qmax)
        rounded = np.asarray(values / scale)
        np.round(rounded, out=rounded)
        np.clip(rounded, -self._qmax, self._qmax, out=rounded)
        meta = QuantizeMeta(state.dtype.str, self._format, state.shape, scale)

        return _encode_quantized(meta, rounded, self._dtype)

    decode = staticmethod(_decode_uniform)


class StochasticQuantize:
    """Use the same scale and format as UniformQuantize with random rounding.

    Choose 4, 8 (default), 16 or 32 bits. Only encoding samples randomness.
    The probability of rounding up is the fractional part of the scaled value.
    """

    def __init__(self, bits: int = 8) -> None:
        self._qmax, self._dtype, self._format = _quantization_params(bits)
        self.bits = int(bits)

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        values = _prepare_state(state, self.bits)
        scale = _dynamic_scale(values, self._qmax)
        scaled = values / scale
        lower = np.floor(scaled)
        rounded = np.asarray(lower + (npr.random(state.shape) < scaled - lower))
        np.clip(rounded, -self._qmax, self._qmax, out=rounded)
        meta = QuantizeMeta(state.dtype.str, self._format, state.shape, scale)
        return _encode_quantized(meta, rounded, self._dtype)

    decode = staticmethod(_decode_uniform)


class BlockUniformQuantize:
    """Apply symmetric quantization to consecutive blocks in C order.

    Choose 4, 8 (default), 16 or 32 bits. Each block has its own scale.
    INT4 packs across block boundaries, with padding only at the array end.
    """

    def __init__(self, block_size: int = 256, bits: int = 8) -> None:
        self._qmax, self._dtype, self._format = _quantization_params(bits)
        self.bits = int(bits)

        if not isinstance(block_size, (int, np.integer)):
            raise TypeError("block_size must be an integer")

        if block_size <= 0:
            raise ValueError("block_size must be positive")

        self.block_size = int(block_size)

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        flat = _prepare_state(state, self.bits).reshape(-1)
        n_blocks = (flat.size + self.block_size - 1) // self.block_size
        padded_size = n_blocks * self.block_size

        if padded_size != flat.size:
            padded = np.zeros(padded_size, dtype=flat.dtype)
            padded[: flat.size] = flat
        else:
            padded = flat

        blocks = padded.reshape(n_blocks, self.block_size)
        max_abs = np.max(np.abs(blocks), axis=1)
        scales = np.where(max_abs > 0, max_abs / self._qmax, 1.0)
        rounded = blocks / scales[:, None]
        np.round(rounded, out=rounded)
        np.clip(rounded, -self._qmax, self._qmax, out=rounded)
        rounded = rounded.reshape(-1)[: flat.size].reshape(state.shape)

        meta = BlockQuantizeMeta(
            source_dtype=state.dtype.str,
            dtype=self._format,
            shape=state.shape,
            block_size=self.block_size,
            scales=tuple(float(scale) for scale in scales),
        )

        return _encode_quantized(meta, rounded, self._dtype)

    def decode(self, meta_bytes: bytes, payload: bytes | memoryview) -> NDArray:
        meta = msgspec.msgpack.decode(meta_bytes, type=BlockQuantizeMeta)
        codes = _decode_quantized(meta, payload).reshape(-1)

        block_size = meta.block_size
        if block_size <= 0:
            raise ValueError("Invalid block size")

        full, tail = divmod(codes.size, block_size)
        if len(meta.scales) != full + (tail > 0):
            raise ValueError("Invalid scale count")

        source_dtype = np.dtype(meta.source_dtype)
        work_dtype = np.result_type(source_dtype, np.float32)

        if codes.itemsize >= 4 or source_dtype.kind in "iu":
            work_dtype = np.dtype(np.float64)

        scales = np.asarray(meta.scales, dtype=work_dtype)
        result = np.empty(codes.size, dtype=work_dtype)
        end = full * block_size

        if full:
            np.multiply(
                codes[:end].reshape(full, block_size),
                scales[:full, None],
                out=result[:end].reshape(full, block_size),
            )

        if tail:
            np.multiply(codes[end:], scales[full], out=result[end:])

        return result.reshape(meta.shape).astype(source_dtype, copy=False)


class FixedUniformQuantize:
    """Round to a fixed positive step using 4, 8, 16 (default) or 32 bits.

    Raise OverflowError if a rounded code exceeds the symmetric range.
    """

    def __init__(self, step: float, bits: int = 16) -> None:
        self._qmax, self._dtype, self._format = _quantization_params(bits)
        self.bits = int(bits)

        _check_positive("step", step)

        self.step = float(step)

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        rounded = _fixed_codes(_prepare_state(state, self.bits), self.step, self._qmax)
        meta = FixedQuantizeMeta(state.dtype.str, self._format, state.shape, self.step)
        return _encode_quantized(meta, rounded, self._dtype)

    def decode(self, meta_bytes: bytes, payload: bytes | memoryview) -> NDArray:
        meta = msgspec.msgpack.decode(meta_bytes, type=FixedQuantizeMeta)
        codes = _decode_quantized(meta, payload)
        return np.asarray(codes * meta.step, dtype=np.dtype(meta.source_dtype))


class DitheredQuantize:
    """Fixed-step quantization with subtractive uniform dither.

    Choose 4, 8, 16 (default) or 32 bits. A transmitted seed lets each
    decoder regenerate and subtract the same dither. Out-of-range codes
    raise OverflowError.
    """

    def __init__(self, step: float, bits: int = 16) -> None:
        self._qmax, self._dtype, self._format = _quantization_params(bits)
        self.bits = int(bits)

        _check_positive("step", step)

        self.step = float(step)

    @staticmethod
    def _dither(meta: DitheredQuantizeMeta) -> NDArray:
        rng = npr.default_rng(meta.seed)
        return rng.uniform(-0.5 * meta.step, 0.5 * meta.step, size=meta.shape)

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        seed = int(npr.randint(0, np.iinfo(np.int32).max))
        meta = DitheredQuantizeMeta(
            state.dtype.str,
            self._format,
            state.shape,
            self.step,
            seed,
        )
        rounded = _fixed_codes(state + self._dither(meta), self.step, self._qmax)

        return _encode_quantized(meta, rounded, self._dtype)

    def decode(self, meta_bytes: bytes, payload: bytes | memoryview) -> NDArray:
        meta = msgspec.msgpack.decode(meta_bytes, type=DitheredQuantizeMeta)
        codes = _decode_quantized(meta, payload)
        restored = codes * meta.step - self._dither(meta)

        return np.asarray(restored, dtype=np.dtype(meta.source_dtype))


# Omit legacy "scale" on packed frames so old decoders reject even a
# one-element packed message. DPQuantize continues to use SignMeta.
class _SignWireMeta(msgspec.Struct, frozen=True, omit_defaults=True):
    source_dtype: str
    shape: tuple[int, ...]
    sign1_lsb_scale: float | None = None
    scale: float | None = None


class SignQuantize:
    """Pack eight signs per byte, least significant bit first in C order.

    One denotes a nonnegative value. Unused high bits are zero. Reconstruct
    each sign as +/- the mean absolute value of the original array.
    """

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        values = state.astype(np.float64) if state.dtype.kind == "i" else state
        scale = float(np.mean(np.abs(values))) if values.size else 0.0
        meta = _SignWireMeta(state.dtype.str, state.shape, sign1_lsb_scale=scale)
        packed = np.packbits(state >= 0, bitorder="little")

        return msgspec.msgpack.encode(meta), packed

    def decode(self, meta_bytes: bytes, payload: bytes | memoryview) -> NDArray:
        meta = msgspec.msgpack.decode(meta_bytes, type=_SignWireMeta)
        if any(dim < 0 for dim in meta.shape):
            raise ValueError("Invalid sign shape")

        if meta.sign1_lsb_scale is None:
            if meta.scale is None:
                raise ValueError("Missing sign scale")

            scale = meta.scale
            signs = np.frombuffer(payload, dtype=np.int8).reshape(meta.shape)

        else:
            scale = meta.sign1_lsb_scale
            size = math.prod(meta.shape)
            packed = np.frombuffer(payload, dtype=np.uint8)

            if meta.scale is not None or packed.size != (size + 7) // 8:
                raise ValueError("Invalid packed sign frame")

            signs = np.unpackbits(packed, count=size, bitorder="little").view(np.int8)
            signs *= 2
            signs -= 1
            signs = signs.reshape(meta.shape)

        return np.asarray(signs * scale, dtype=np.dtype(meta.source_dtype))


class DPQuantize:
    """
    One-bit randomized quantization with local differential privacy.

    Each element is clipped to [-bound, bound] and randomized to -1 or +1.
    This is equivalent to stochastic sign quantization followed by binary
    randomized response.
    For a fixed-shape array of d elements, this mechanism allocates epsilon/d
    to each element, providing epsilon-local differential privacy for one
    complete array release (assuming the shape and dtype are public).

    For a clipped value x, let alpha = tanh(epsilon / (2 * d)). Then

        P(q = +1 | x) = (1 + alpha * x / bound) / 2.

    Decoding returns q * bound / alpha, an unbiased estimate of the clipped
    value. This estimate can be very noisy, particularly for large arrays or
    small epsilon. Each quantized sign uses one int8 byte (not bit-packed).

    Randomness is generated with a cryptographically secure source; no random
    seed is transmitted. Repeated releases consume additional privacy budget.

    Parameters
    ----------
    epsilon : float
        Positive privacy budget for an entire array per encode call.

    bound : float
        Positive, public absolute clipping bound for every array element.
        It must not be estimated from the private state being transmitted.
    """

    def __init__(self, epsilon: float, bound: float) -> None:
        _check_positive("epsilon", epsilon)
        _check_positive("bound", bound)

        self.epsilon = float(epsilon)
        self.bound = float(bound)

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        # NaN or infinity can produce invalid probabilities and violate the LDP guarantee.
        if not np.all(np.isfinite(state)):
            raise ValueError("state must contain only finite values")

        alpha = min(float(np.tanh(self.epsilon / (2 * state.size))), 1.0 - 1e-12)
        scale = self.bound / alpha

        clipped = np.clip(
            state.astype(np.float64, copy=False),
            -self.bound,
            self.bound,
        )
        probabilities = 0.5 * (1.0 + alpha * clipped / self.bound)

        # Secure independent uniforms; the seed is never shared with peers.
        raw = np.frombuffer(secrets.token_bytes(8 * state.size), dtype=np.uint64)
        uniforms = (raw >> 11) * (1.0 / (1 << 53))
        quantized_state = np.where(
            uniforms.reshape(state.shape) < probabilities,
            1,
            -1,
        ).astype(np.int8)

        meta = SignMeta(source_dtype=state.dtype.str, shape=state.shape, scale=scale)
        meta_bytes = msgspec.msgpack.encode(meta)
        return meta_bytes, quantized_state

    def decode(self, meta_bytes: bytes, payload: bytes | memoryview) -> NDArray:
        meta = msgspec.msgpack.decode(meta_bytes, type=SignMeta)
        source_dtype = np.dtype(meta.source_dtype)
        quantized_state = np.frombuffer(payload, dtype=np.int8).reshape(meta.shape)
        return (quantized_state * meta.scale).astype(source_dtype, copy=False)


def _check_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _gaussian_scale(epsilon: float, delta: float, sensitivity: float) -> float:
    """Calibrate one Gaussian release using Balle and Wang (2018), Eq. (6).

    https://proceedings.mlr.press/v80/balle18a.html
    Search over sigma / sensitivity. The privacy loss bound decreases
    monotonically as this ratio increases.
    """
    _check_positive("epsilon", epsilon)
    _check_positive("sensitivity", sensitivity)
    if not 0 < delta < 1:
        raise ValueError("delta must be between 0 and 1, exclusive")

    def meets_budget(ratio: float) -> bool:
        mu = 1.0 / ratio
        a = epsilon * ratio - 0.5 * mu
        b = epsilon * ratio + 0.5 * mu

        # The first tail alone is an upper bound. This also handles underflow.
        first = 0.5 * math.erfc(a / math.sqrt(2.0))
        if first <= delta:
            return True

        if b < 8.0:
            second = math.exp(epsilon) * 0.5 * math.erfc(b / math.sqrt(2.0))
        else:
            # exp(epsilon) * Phi(-b) = phi(a) * Phi(-b) / phi(b).
            # Evaluate the Mills ratio by its continued fraction to avoid
            # multiplying an overflowing exponential by an underflowing tail.
            tail = 0.0
            for i in range(24, 0, -1):
                tail = i / (b + tail)
            second = math.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi) / (b + tail)

        # Allow for rounding when the two tails nearly cancel.
        return first - second + 1e-12 * first <= delta

    low, high = 0.0, 1.0
    while not meets_budget(high):
        low, high = high, 2.0 * high
        if not math.isfinite(high):
            raise ValueError("Gaussian noise scale exceeds floating-point range")

    while high - low > 1e-12 * high:
        mid = low + (high - low) * 0.5
        if meets_budget(mid):
            high = mid
        else:
            low = mid

    return high * sensitivity


class LaplaceNoise:
    """
    Add independent Laplace noise to a floating-point array.

    Parameters
    ----------
    loc : float, optional
        Location of the noise distribution. Defaults to 0.
    scale : float, optional
        Positive Laplace scale. The variance is twice the squared scale.
    seed : int | None, optional
        Seed for a private NumPy generator. If omitted, use the global
        NumPy random state, preserving existing experiment seeding.
    """

    def __init__(
        self, loc: float = 0.0, scale: float = 1.0, *, seed: int | None = None
    ) -> None:
        if not math.isfinite(loc):
            raise ValueError("loc must be finite")
        _check_positive("scale", scale)
        self.loc = loc
        self.scale = scale
        self._rng = npr.default_rng(seed) if seed is not None else None

    @classmethod
    def from_privacy_budget(
        cls, epsilon: float, sensitivity: float, *, seed: int | None = None
    ) -> "LaplaceNoise":
        """
        Set the Laplace scale for one simulated epsilon-DP release.

        Supply the global L1 sensitivity of the entire released array.
        Both epsilon and sensitivity must be finite and positive.
        This helper does not clip inputs or account for repeated releases.
        NumPy sampling is intended for experiments, not secure DP deployment.
        """
        _check_positive("epsilon", epsilon)
        _check_positive("sensitivity", sensitivity)
        return cls(scale=sensitivity / epsilon, seed=seed)

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        if state.dtype.kind != "f":
            raise TypeError("LaplaceNoise requires a floating-point array")
        rng = npr if self._rng is None else self._rng
        noise = rng.laplace(self.loc, self.scale, size=state.shape)
        noisy_state = state + noise.astype(state.dtype, copy=False)
        return _encode_array(np.asarray(noisy_state))

    decode = staticmethod(_decode_array)


class GaussianNoise:
    """
    Add independent Gaussian noise to a floating-point array.

    Parameters
    ----------
    loc : float, optional
        Mean of the noise distribution. Defaults to 0.
    scale : float, optional
        Positive standard deviation. Defaults to 1.
    seed : int | None, optional
        Seed for a private NumPy generator. If omitted, use the global
        NumPy random state, preserving existing experiment seeding.
    """

    def __init__(
        self, loc: float = 0.0, scale: float = 1.0, *, seed: int | None = None
    ) -> None:
        if not math.isfinite(loc):
            raise ValueError("loc must be finite")
        _check_positive("scale", scale)
        self.loc = loc
        self.scale = scale
        self._rng = npr.default_rng(seed) if seed is not None else None

    @classmethod
    def from_privacy_budget(
        cls,
        epsilon: float,
        delta: float,
        sensitivity: float,
        *,
        seed: int | None = None,
    ) -> "GaussianNoise":
        """
        Calibrate one simulated (epsilon, delta)-DP Gaussian release.

        Supply the global L2 sensitivity of the entire released array.
        Use finite positive epsilon and sensitivity, with 0 < delta < 1.
        Calibration runs once at construction using the analytic Gaussian
        mechanism of Balle and Wang (2018). The numerical search uses a
        small rounding margin and may overestimate the required scale.
        This helper does not clip inputs or account for repeated releases.
        NumPy sampling is intended for experiments, not secure DP deployment.
        """
        scale = _gaussian_scale(epsilon, delta, sensitivity)
        return cls(scale=scale, seed=seed)

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        if state.dtype.kind != "f":
            raise TypeError("GaussianNoise requires a floating-point array")
        rng = npr if self._rng is None else self._rng
        noise = rng.normal(self.loc, self.scale, size=state.shape)
        noisy_state = state + noise.astype(state.dtype, copy=False)
        return _encode_array(np.asarray(noisy_state))

    decode = staticmethod(_decode_array)


class TruncatedLaplaceNoise:
    """
    Add independent truncated Laplace noise to a floating-point array.

    Parameters
    ----------
    low : float
        Lower bound of the noise.
    high : float
        Upper bound of the noise.
    loc : float, optional
        Location of the underlying Laplace distribution.
        Defaults to 0.0.
    scale : float, optional
        Scale of the underlying Laplace distribution.
        Defaults to 1.0.
    seed : int | None, optional
        Seed for an independent random number generator.
    """

    _LIMIT = np.nextafter(1.0, 0.0)

    def __init__(
        self,
        low: float,
        high: float,
        loc: float = 0.0,
        scale: float = 1.0,
        *,
        seed: int | None = None,
    ) -> None:
        if not math.isfinite(low) or not math.isfinite(high):
            raise ValueError("low and high must be finite")
        if low >= high:
            raise ValueError("low must be less than high")
        if not math.isfinite(loc):
            raise ValueError("loc must be finite")

        _check_positive("scale", scale)

        self.low = low
        self.high = high
        self.loc = loc
        self.scale = scale
        self._rng = npr.default_rng(seed) if seed is not None else None

        # Mode of the truncated distribution.
        self._mode = min(max(loc, low), high)

        # Precompute the transformed sampling interval.
        self._left = math.expm1((low - self._mode) / scale)
        self._right = -math.expm1((self._mode - high) / scale)

    def _sample(self, shape: tuple[int, ...]) -> NDArray:
        rng = npr if self._rng is None else self._rng

        u = rng.uniform(self._left, self._right, size=shape)
        u = np.clip(u, -self._LIMIT, self._LIMIT)

        noise = self._mode - self.scale * np.sign(u) * np.log1p(-np.abs(u))

        return np.clip(noise, self.low, self.high)

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        if state.dtype.kind != "f":
            raise TypeError("TruncatedLaplaceNoise requires a floating-point array")

        noise = self._sample(state.shape)
        noisy_state = state + noise.astype(state.dtype, copy=False)
        return _encode_array(np.asarray(noisy_state))

    decode = staticmethod(_decode_array)
