import math
import secrets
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


class _SparseK:
    """Shared sparse format: little-endian uint32 indices followed by values."""

    def __init__(self, k: int | None = None, *, ratio: float | None = None) -> None:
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

        self.k = int(k) if k is not None else None
        self.ratio = ratio

    def _select(self, flat: NDArray, count: int) -> NDArray:
        raise NotImplementedError

    def _encode(
        self,
        state: NDArray,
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

        if self.k is not None:
            count = min(self.k, size)
        else:
            assert self.ratio is not None
            count = math.ceil(self.ratio * size)

        meta = SparseMeta(dtype=state.dtype.str, shape=state.shape, count=count)
        meta_bytes = msgspec.msgpack.encode(meta)
        flat = state.ravel()
        if count == size:
            # Full selection, including an empty array, needs no indices.
            return meta_bytes, flat.view(np.uint8)

        indices = self._select(flat, count)
        offset = count * _INDEX_DTYPE.itemsize
        payload = np.empty(offset + count * state.itemsize, dtype=np.uint8)
        payload[:offset].view(_INDEX_DTYPE)[:] = indices
        values = payload[offset:].view(state.dtype)
        values[:] = flat[indices]
        if unbiased:
            values *= np.float64(size / count)
        return meta_bytes, payload

    @staticmethod
    def decode(meta_bytes: bytes, payload: bytes | memoryview) -> NDArray:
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


class TopK(_SparseK):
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

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        return self._encode(state)

    def _select(self, flat: NDArray, count: int) -> NDArray:
        if flat.dtype.kind == "u":
            magnitude = flat
        elif flat.dtype.kind == "i":
            # The magnitude of the most negative integer needs an unsigned dtype.
            magnitude = np.abs(flat).view(f"u{flat.itemsize}")
        else:
            magnitude = np.abs(flat)
        return np.argpartition(magnitude, -count)[-count:]


class RandomK(_SparseK):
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
        super().__init__(k, ratio=ratio)
        self.unbiased = unbiased
        self._rng = npr.default_rng(seed)

    def _select(self, flat: NDArray, count: int) -> NDArray:
        return self._rng.choice(flat.size, size=count, replace=False, shuffle=False)

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        return self._encode(state, unbiased=self.unbiased)


class UniformQuantize:
    """
    Dynamic symmetric uniform quantization transform.

    The input state is quantized element-wise to a signed integer type using
    a scale determined from the maximum absolute value of the current state.
    The quantization levels are uniformly spaced and symmetric around zero.

    For a quantization range [-q_max, q_max], the scale is defined as

        scale = max(abs(state)) / q_max,

    and the state is quantized as

        q = clip(round(state / scale), -q_max, q_max).

    During decoding, the quantized state is dequantized by multiplying it by
    the transmitted scale and converted back to the original data type.

    Parameters
    ----------
    dtype : str, optional
        Signed integer data type used for quantization.
        Defaults to ``"int8"``.

    Raises
    ------
    TypeError
        If ``dtype`` is not a signed integer data type.
    """

    def __init__(self, dtype: str = "int8") -> None:
        dtype_ = np.dtype(dtype)

        if not np.issubdtype(dtype_, np.signedinteger):
            raise TypeError("dtype must be a signed integer dtype")

        info = np.iinfo(dtype_)

        self.dtype = dtype_
        self._qmax = min(abs(info.min), info.max)

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        source_dtype = state.dtype.str

        if state.size == 0:
            scale = 1.0
        else:
            max_abs = float(np.max(np.abs(state)))
            scale = max_abs / self._qmax if max_abs > 0 else 1.0

        scaled_state = state / scale
        rounded_state = np.asarray(np.round(scaled_state))
        np.clip(rounded_state, -self._qmax, self._qmax, out=rounded_state)

        quantized_state = rounded_state.astype(self.dtype, copy=False)

        meta = QuantizeMeta(
            source_dtype=source_dtype,
            dtype=self.dtype.str,
            shape=quantized_state.shape,
            scale=scale,
        )

        meta_bytes = msgspec.msgpack.encode(meta)

        return meta_bytes, quantized_state

    def decode(self, meta_bytes: bytes, payload: bytes | memoryview) -> NDArray:
        meta = msgspec.msgpack.decode(meta_bytes, type=QuantizeMeta)

        dtype = np.dtype(meta.dtype)
        source_dtype = np.dtype(meta.source_dtype)

        quantized_state = np.frombuffer(payload, dtype=dtype).reshape(meta.shape)

        return (quantized_state * meta.scale).astype(source_dtype, copy=False)


class BlockUniformQuantize:
    """
    Block-wise dynamic symmetric uniform quantization transform.

    The input state is flattened and divided into fixed-size blocks.
    Each block is quantized independently using a scale determined by
    the maximum absolute value within that block.

    For each block, the scale is defined as

        scale = max(abs(block)) / q_max,

    where ``q_max`` is the maximum positive value representable by the
    target signed integer type.

    Parameters
    ----------
    block_size : int, optional
        Number of elements per quantization block.
        Defaults to ``256``.

    dtype : str, optional
        Signed integer data type used for quantization.
        Defaults to ``"int8"``.

    Raises
    ------
    ValueError
        If ``block_size`` is not positive.

    TypeError
        If ``dtype`` is not a signed integer data type.
    """

    def __init__(self, block_size: int = 256, dtype: str = "int8") -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")

        dtype_ = np.dtype(dtype)

        if not np.issubdtype(dtype_, np.signedinteger):
            raise TypeError("dtype must be a signed integer dtype")

        info = np.iinfo(dtype_)

        self.block_size = block_size
        self.dtype = dtype_
        self._qmax = min(abs(info.min), info.max)

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        flat_state = state.reshape(-1)

        n_blocks = (flat_state.size + self.block_size - 1) // self.block_size

        padded_size = n_blocks * self.block_size

        padded_state = np.zeros(padded_size, dtype=state.dtype)
        padded_state[: flat_state.size] = flat_state

        blocks = padded_state.reshape(n_blocks, self.block_size)

        max_abs = np.max(np.abs(blocks), axis=1)

        scales = np.where(max_abs > 0, max_abs / self._qmax, 1.0)

        scaled_blocks = blocks / scales[:, None]
        rounded_blocks = np.round(scaled_blocks)

        np.clip(rounded_blocks, -self._qmax, self._qmax, out=rounded_blocks)
        quantized_blocks = rounded_blocks.astype(self.dtype, copy=False)

        quantized_state = quantized_blocks.reshape(-1)[: flat_state.size].reshape(
            state.shape
        )

        meta = BlockQuantizeMeta(
            source_dtype=state.dtype.str,
            dtype=self.dtype.str,
            shape=state.shape,
            block_size=self.block_size,
            scales=tuple(float(scale) for scale in scales),
        )

        meta_bytes = msgspec.msgpack.encode(meta)

        return meta_bytes, quantized_state

    def decode(self, meta_bytes: bytes, payload: bytes | memoryview) -> NDArray:
        meta = msgspec.msgpack.decode(meta_bytes, type=BlockQuantizeMeta)

        dtype = np.dtype(meta.dtype)
        source_dtype = np.dtype(meta.source_dtype)

        quantized_state = np.frombuffer(payload, dtype=dtype).reshape(meta.shape)
        flat_state = quantized_state.reshape(-1)

        scales = np.asarray(meta.scales, dtype=source_dtype)

        n_full_blocks = flat_state.size // meta.block_size
        full_size = n_full_blocks * meta.block_size

        dequantized_state = np.empty(flat_state.size, dtype=source_dtype)

        if n_full_blocks > 0:
            block_size = meta.block_size

            full_blocks = flat_state[:full_size].reshape(n_full_blocks, block_size)
            output_blocks = dequantized_state[:full_size].reshape(
                n_full_blocks, block_size
            )

            np.multiply(full_blocks, scales[:n_full_blocks, None], out=output_blocks)

        if full_size < flat_state.size:
            np.multiply(
                flat_state[full_size:],
                scales[n_full_blocks],
                out=dequantized_state[full_size:],
            )

        return dequantized_state.reshape(meta.shape)


class FixedUniformQuantize:
    """
    Fixed-step symmetric uniform quantization transform.

    Each state element is quantized using a fixed quantization step.
    In the absence of saturation, the element-wise quantization error
    is bounded by half of the quantization step.

    Parameters
    ----------
    step : float
        Quantization step size.

    dtype : str, optional
        Signed integer data type used for quantization.
        Defaults to ``"int16"``.
    """

    def __init__(self, step: float, dtype: str = "int16") -> None:
        if step <= 0:
            raise ValueError("step must be positive")

        dtype_ = np.dtype(dtype)

        if not np.issubdtype(dtype_, np.signedinteger):
            raise TypeError("dtype must be a signed integer dtype")

        info = np.iinfo(dtype_)

        self.step = step
        self.dtype = dtype_
        self._qmax = min(abs(info.min), info.max)

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        scaled_state = state / self.step
        rounded_state = np.round(scaled_state)

        if np.any(np.abs(rounded_state) > self._qmax):
            raise OverflowError("state exceeds the representable quantization range")

        quantized_state = rounded_state.astype(self.dtype, copy=False)

        meta = FixedQuantizeMeta(
            source_dtype=state.dtype.str,
            dtype=self.dtype.str,
            shape=state.shape,
            step=self.step,
        )

        meta_bytes = msgspec.msgpack.encode(meta)

        return meta_bytes, quantized_state

    def decode(self, meta_bytes: bytes, payload: bytes | memoryview) -> NDArray:
        meta = msgspec.msgpack.decode(meta_bytes, type=FixedQuantizeMeta)

        dtype = np.dtype(meta.dtype)
        source_dtype = np.dtype(meta.source_dtype)

        quantized_state = np.frombuffer(payload, dtype=dtype).reshape(meta.shape)

        return (quantized_state * meta.step).astype(source_dtype, copy=False)


class StochasticQuantize:
    """
    Dynamic symmetric uniform quantization with stochastic rounding.

    The quantization scale is determined from the maximum absolute value
    of the current state. Each scaled value is randomly rounded to one
    of its two neighboring integer levels such that the reconstructed
    value is unbiased in expectation.

    Parameters
    ----------
    dtype : str, optional
        Signed integer data type used for quantization.
        Defaults to ``"int8"``.
    """

    def __init__(self, dtype: str = "int8") -> None:
        dtype_ = np.dtype(dtype)

        if not np.issubdtype(dtype_, np.signedinteger):
            raise TypeError("dtype must be a signed integer dtype")

        info = np.iinfo(dtype_)

        self.dtype = dtype_
        self._qmax = min(abs(info.min), info.max)

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        if state.size == 0:
            scale = 1.0
        else:
            max_abs = float(np.max(np.abs(state)))
            scale = max_abs / self._qmax if max_abs > 0 else 1.0

        scaled_state = state / scale

        lower = np.floor(scaled_state)
        probability = scaled_state - lower

        random_values = npr.random(state.shape)

        quantized_state = np.asarray(lower + (random_values < probability))
        np.clip(quantized_state, -self._qmax, self._qmax, out=quantized_state)
        quantized_state = quantized_state.astype(self.dtype, copy=False)

        meta = QuantizeMeta(
            source_dtype=state.dtype.str,
            dtype=self.dtype.str,
            shape=state.shape,
            scale=scale,
        )

        meta_bytes = msgspec.msgpack.encode(meta)

        return meta_bytes, quantized_state

    def decode(self, meta_bytes: bytes, payload: bytes | memoryview) -> NDArray:
        meta = msgspec.msgpack.decode(meta_bytes, type=QuantizeMeta)

        dtype = np.dtype(meta.dtype)
        source_dtype = np.dtype(meta.source_dtype)

        quantized_state = np.frombuffer(payload, dtype=dtype).reshape(meta.shape)

        return (quantized_state * meta.scale).astype(source_dtype, copy=False)


class SignQuantize:
    """
    Sign-based quantization transform.

    Each state element is represented by its sign, while a shared scale
    is computed as the mean absolute value of the state. The decoded
    state is reconstructed as

        scale * sign(state).

    The encoded payload uses ``int8`` values in ``{-1, 1}``.

    Notes
    -----
    Although this is a sign quantizer, the current implementation stores
    each sign as an ``int8`` value. It therefore uses one byte per element
    rather than packing signs into individual bits.
    """

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        if state.size == 0:
            scale = 0.0
        else:
            scale = float(np.mean(np.abs(state)))

        quantized_state = np.where(state >= 0, 1, -1).astype(np.int8, copy=False)

        meta = SignMeta(source_dtype=state.dtype.str, shape=state.shape, scale=scale)

        meta_bytes = msgspec.msgpack.encode(meta)

        return meta_bytes, quantized_state

    def decode(self, meta_bytes: bytes, payload: bytes | memoryview) -> NDArray:
        meta = msgspec.msgpack.decode(meta_bytes, type=SignMeta)

        source_dtype = np.dtype(meta.source_dtype)

        quantized_state = np.frombuffer(payload, dtype=np.int8).reshape(meta.shape)

        return (quantized_state * meta.scale).astype(source_dtype, copy=False)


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
        # A finite, positive epsilon is required for a valid privacy budget.
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")

        # A finite, positive bound ensures valid clipping and randomization probabilities.
        if not np.isfinite(bound) or bound <= 0:
            raise ValueError("bound must be finite and positive")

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


class DitheredQuantize:
    """
    Fixed-step uniform quantization with subtractive dithering.

    Before quantization, independent uniform dither is added to each
    state element. The same dither is regenerated during decoding from
    a transmitted random seed and subtracted from the reconstructed
    state.

    In the absence of saturation, the element-wise reconstruction error
    is bounded by half of the quantization step.

    Parameters
    ----------
    step : float
        Quantization step size.

    dtype : str, optional
        Signed integer data type used for quantization.
        Defaults to ``"int16"``.

    Raises
    ------
    ValueError
        If ``step`` is not positive.

    TypeError
        If ``dtype`` is not a signed integer data type.
    """

    def __init__(self, step: float, dtype: str = "int16") -> None:
        if step <= 0:
            raise ValueError("step must be positive")

        dtype_ = np.dtype(dtype)

        if not np.issubdtype(dtype_, np.signedinteger):
            raise TypeError("dtype must be a signed integer dtype")

        info = np.iinfo(dtype_)

        self.step = step
        self.dtype = dtype_
        self._qmax = min(abs(info.min), info.max)

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        seed = int(npr.randint(0, np.iinfo(np.int32).max))

        rng = np.random.default_rng(seed)

        dither = rng.uniform(-0.5 * self.step, 0.5 * self.step, size=state.shape)

        scaled_state = (state + dither) / self.step
        rounded_state = np.round(scaled_state)

        if np.any(np.abs(rounded_state) > self._qmax):
            raise OverflowError("state exceeds the representable quantization range")

        quantized_state = rounded_state.astype(self.dtype, copy=False)

        meta = DitheredQuantizeMeta(
            source_dtype=state.dtype.str,
            dtype=self.dtype.str,
            shape=state.shape,
            step=self.step,
            seed=seed,
        )

        meta_bytes = msgspec.msgpack.encode(meta)

        return meta_bytes, quantized_state

    def decode(self, meta_bytes: bytes, payload: bytes | memoryview) -> NDArray:
        meta = msgspec.msgpack.decode(meta_bytes, type=DitheredQuantizeMeta)

        dtype = np.dtype(meta.dtype)
        source_dtype = np.dtype(meta.source_dtype)

        quantized_state = np.frombuffer(payload, dtype=dtype).reshape(meta.shape)

        rng = np.random.default_rng(meta.seed)

        dither = rng.uniform(-0.5 * meta.step, 0.5 * meta.step, size=meta.shape)

        reconstructed_state = quantized_state * meta.step - dither

        return reconstructed_state.astype(source_dtype, copy=False)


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
