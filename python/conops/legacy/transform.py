"""Original uniform quantizer for reproducing legacy experiments."""

import msgspec
import numpy as np
from numpy.typing import NDArray


class QuantizeMeta(msgspec.Struct, frozen=True):
    source_dtype: str
    dtype: str
    shape: tuple[int, ...]
    scale: float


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
        rounded_state = np.round(scaled_state)
        clipped_state = np.clip(rounded_state, -self._qmax, self._qmax)

        quantized_state = clipped_state.astype(self.dtype, copy=False)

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
