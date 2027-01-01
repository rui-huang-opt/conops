# Data transforms

[Quick start](../README.md#quick-start) · [Network guide](network.md) · [Buffer ownership](network.md#buffer-ownership)

A transform controls what a node sends and how the receiver reconstructs an array. Use it to change precision, sparsify updates, add noise, or define a custom representation. Import the built-in transforms from `conops.transform`.

## Default and per-call transforms

By default, `Network` uses `Identity()`. Set `transform` when constructing the network to change this default. Per-call overrides were introduced in ConOps 0.9.3. The current Rust-backed API supports the keyword-only `transform` argument on `exchange()`, `exchange_with_local()`, `neighborwise_exchange()` and `laplacian()`.

| Argument on a call | Transform used |
|---|---|
| Omitted or `transform=None` | The instance configured on the network |
| `transform=Identity()` | Original precision, even if the default quantizes |
| `transform=q8` | The supplied instance for this call only |

For example, a model and a gradient tracker can use different precisions on the same TCP connections. Assume `node_id`, a [communication graph](network.md#graph-and-neighbor-ids) named `graph`, and floating-point arrays `model` and `tracker` are already defined. Every node must exchange the model first and the tracker second.

```python
from conops import Network
from conops.transform import UniformQuantize

q8 = UniformQuantize(bits=8)
q16 = UniformQuantize(bits=16)
network = Network(node_id, graph[node_id], transform=q16)

try:
    network.start()
    network.wait_connected(timeout=30)
    models = network.exchange(model, transform=q8, timeout=30)
    trackers = network.exchange(tracker, timeout=30)
finally:
    network.close()
```

The second call uses `q16`. The override leaves the network default unchanged. ConOps uses the selected instance to encode outgoing data and decode incoming data. Choose compatible transforms on both ends of each edge. The protocol does not negotiate this choice.

See [multi_vars.py](../examples/multi_vars.py) for a complete two-variable example.

## Built-in transforms

The five quantizers with a `bits` parameter accept `4`, `8`, `16` or `32`. The table shows their defaults. Decoding restores the original array shape and dtype. Quantization can still change the values.

| Transform | Encoding and reconstruction |
|---|---|
| `Identity()` | Preserve the values, shape and dtype. Decoding can return a view of the payload. |
| `UniformQuantize(bits=8)` | Set one symmetric scale from the maximum absolute value of the array and round to the nearest level. |
| `BlockUniformQuantize(block_size=256, bits=8)` | Flatten the array and use a separate scale per block. Restore the original shape on decode. |
| `FixedUniformQuantize(step, bits=16)` | Round on a fixed grid. Raise `OverflowError` if a rounded value exceeds the available symmetric range. |
| `StochasticQuantize(bits=8)` | Use a dynamic scale and randomly round each value to one of the two neighboring levels. |
| `DitheredQuantize(step, bits=16)` | Add uniform dither before rounding and transmit its seed so the decoder can subtract the same dither. Out-of-range values raise `OverflowError`. |
| `SignQuantize()` | Pack eight signs per byte and send the mean absolute value as a shared scale. Zero maps to the positive sign. |
| `TopK(k=100)` | Keep the coordinates with the largest absolute values. |
| `RandomK(ratio=0.1)` | Sample coordinates uniformly without replacement. |
| `LaplaceNoise(loc=0.0, scale=1.0)` | Add Laplace noise with variance `2 * scale**2`. |
| `GaussianNoise(loc=0.0, scale=1.0)` | Add Gaussian noise with standard deviation `scale`. |
| `TruncatedLaplaceNoise(low, high, loc=0.0, scale=1.0)` | Sample Laplace noise conditioned on the specified interval. |
| `DPQuantize(epsilon, bound)` | Clip each element to a public bound and transmit each randomized sign as one int8 byte. The encoder divides the per-array budget across elements. |

### Choosing a quantizer

Start with `UniformQuantize(bits=8)` for a single scale per array. If a few large entries dominate the scale, try `BlockUniformQuantize(block_size=256, bits=4)`. Smaller blocks adapt to local magnitudes but require more scales in the metadata. With a known range, `FixedUniformQuantize` keeps the same grid across exchanges.

The five configurable quantizers use symmetric signed codes from `-qmax` to `qmax`, where `qmax = 2**(bits - 1) - 1`. At 4 bits, the 15 levels run from −7 to 7. For dynamic uniform quantization, the scale is the maximum absolute value divided by `qmax`. Empty or all-zero inputs use a scale of 1.

For an array of `N` elements, the following sizes exclude metadata and network framing.

| Representation | Payload bytes | Example with 25,601 elements |
|---|---:|---:|
| FP32 with `Identity()` | `4 * N` | 102,404 |
| INT32 | `4 * N` | 102,404 |
| INT16 | `2 * N` | 51,202 |
| INT8 | `N` | 25,601 |
| Packed INT4 | `(N + 1) // 2` | 12,801 |
| `SignQuantize()` | `(N + 7) // 8` | 3,201 |
| `DPQuantize(epsilon, bound)` | `N` | 25,601 |

**INT4.** ConOps flattens the codes in C order and packs each pair into a byte using four-bit two’s complement. The first code occupies the low four bits. For example, `[-7, 7, -1]` becomes `[0x79, 0x0F]`. Only the final byte may have four unused high bits, even when the block size is odd.

**Sign.** `SignQuantize()` packs signs in C order, starting with the least significant bit. A set bit means the input was nonnegative. Decoding multiplies each recovered sign by the mean absolute value of the input. Both packed formats zero unused high bits and recover the element count from the original shape.

### Migrating from dtype

For the current API, replace `UniformQuantize(dtype="int8")` with `UniformQuantize(bits=8)`. Apply the same change to the other four configurable quantizers. To reproduce older experiments with the original implementation, install the [legacy extra](network.md#legacy-api) and import the legacy class explicitly.

```python
from conops.legacy import UniformQuantize as LegacyUniformQuantize

legacy_q8 = LegacyUniformQuantize(dtype="int8")
```

The current decoders can read earlier INT8, INT16 and unpacked sign messages. Upgrade all participants before sending packed INT4 or packed signs. Older decoders cannot read these formats.

### Measuring encoded size

Inspect a representative array outside the training loop with a separate transform instance. Calling `encode()` can draw random numbers or advance internal state.

```python
import numpy as np

from conops.transform import BlockUniformQuantize

x = np.linspace(-1.0, 1.0, 25_601, dtype=np.float32)
q = BlockUniformQuantize(block_size=256, bits=4)
meta, payload = q.encode(x)

print("Input bytes", x.nbytes)
print("Payload bytes", payload.nbytes)
print("Metadata bytes", len(meta))
print("Encoded bytes", len(meta) + payload.nbytes)
```

This example sends 12,801 payload bytes and stores 101 block scales in the metadata. For the current DATA format, add 13 bytes for the type, exchange ID and metadata length when checking [message limits](network.md#message-limits). The outer four-byte length prefix is separate.

## Sparsification

Use `TopK` to preserve large updates or `RandomK` to give each coordinate the same chance of being selected. Pass exactly one of `k` (a positive integer) or `ratio` (in `(0, 1]`). For an array of size `n`, the retained count is `min(k, n)` or `ceil(ratio * n)`.

```python
from conops.transform import RandomK, TopK

largest = TopK(ratio=0.01)
sample = RandomK(k=2_000, unbiased=True, seed=42)

local, received = network.exchange_with_local(x, transform=largest)
updates = network.exchange(delta, transform=sample)
```

Both transforms select across the entire flattened array in C order. Decoding restores a dense array with the original shape and dtype, filling omitted coordinates with zeros. Use finite real floating-point or integer inputs. `TopK` may choose any of the coordinates tied at the cutoff.

By default, `RandomK` keeps selected values unchanged. With `unbiased=True`, it requires floating-point input and multiplies each selected value by `n / retained_count` so the reconstruction equals the input in expectation. Reuse the instance across iterations to advance its generator. Use different seeds on different nodes when you want independent sampling patterns.

For a partial selection, each retained coordinate costs four bytes for its index plus the original value size. Keeping 1% of 200,000 float64 values takes 24,000 payload bytes, compared with 1,600,000 for the dense array. Empty and full selections omit indices. Sparse encoding can increase the payload size at high retention ratios.

## Local reconstruction

`exchange_with_local()` encodes the outgoing state once and decodes that same metadata and payload locally. It returns `(local, received)`. The dictionary contains neighbor IDs only. A deterministic decoder reconstructs the same values locally and remotely, even if encoding uses random rounding.

For example, an algorithm that tracks compressed updates can advance its local estimate with the exact increment sent to its neighbors.

```python
from conops.transform import StochasticQuantize

q = StochasticQuantize(bits=8)
delta = x - estimate
local_delta, peer_deltas = network.exchange_with_local(delta, transform=q, timeout=30)
estimate = estimate + local_delta
```

Re-encoding `delta` could sample a different increment. Use `peer_deltas` to update neighbor estimates according to your algorithm. The network does not maintain those estimates.

`laplacian()` uses the original local state. For [weighted aggregation](network.md#weighted-aggregation), the application chooses the local term. If the local term must also be quantized or perturbed, compute the combination yourself from `local` and `received`.

## Noise and privacy experiments

The three additive noise transforms require real floating-point arrays and preserve their dtype. Choose a finite `loc` and a positive finite `scale`.

```python
from conops.transform import GaussianNoise, LaplaceNoise, TruncatedLaplaceNoise

noise = TruncatedLaplaceNoise(low=-0.1, high=0.1, scale=0.02)
local, received = network.exchange_with_local(x, transform=noise)
```

`TruncatedLaplaceNoise` draws from the underlying Laplace distribution conditioned on `low <= noise <= high`. Use finite bounds with `low < high`. The bounds apply to the noise before casting. The transmitted state can lie outside that interval. Asymmetric truncation can shift the mean away from `loc`.

`exchange()`, `exchange_with_local()` and `laplacian()` encode once, so every neighbor receives the same noisy state. For a fresh draw per outgoing edge, use the following pattern.

```python
states = {nbr: x for nbr in network.neighbors}
received = network.neighborwise_exchange(states, transform=GaussianNoise(scale=0.01))
```

For reproducible simulations, pass `seed` once and reuse the instance. With `seed=None`, the noise transforms use NumPy's global random state. `RandomK` always uses its own generator.

### Calibrating noise for one release

Replace `DPMechanism(epsilon, sensitivity)` with `LaplaceNoise.from_privacy_budget(epsilon=epsilon, sensitivity=sensitivity)`. Both calibration helpers require positive finite `epsilon` and `sensitivity`. Supply the global sensitivity of the entire released array under your chosen adjacency definition.

```python
laplace = LaplaceNoise.from_privacy_budget(epsilon=1.0, sensitivity=0.1)
gaussian = GaussianNoise.from_privacy_budget(
    epsilon=1.0, delta=1e-5, sensitivity=0.1
)
```

- Laplace calibration uses L1 sensitivity and sets `scale = sensitivity / epsilon`.
- Gaussian calibration uses L2 sensitivity and requires `0 < delta < 1`. It computes the scale numerically at construction using the [analytic Gaussian mechanism](https://proceedings.mlr.press/v80/balle18a.html).
- Truncation changes the distribution. The ordinary Laplace calibration does not carry over to `TruncatedLaplaceNoise`.

These helpers support experiments. They do not estimate sensitivity, clip inputs, provide secure randomness or account for repeated releases. A privacy analysis must cover all iterations and independently sampled messages to different neighbors. Keep reproducible seeds for simulations.

`DPQuantize` separately clips values to a public bound and randomizes signs. Use a nonempty finite array with public shape and dtype. Choose a positive public bound independently of the private sample.

## Stateful transforms

Keep each transform instance outside the training loop when it carries history. Give separate instances to variables with independent histories, even if they have identical shapes and dtypes.

`neighborwise_exchange()` accepts a single instance and calls its encoder once per neighbor. A single residual stored on that instance would carry over from one neighbor to the next. For per-edge error feedback, keep residuals in the algorithm and prepare each outgoing array separately.

A transform can change its state during encoding, before a message is submitted. ConOps does not roll back transform state on failure. Decide how to restore or reset that state when restarting a session or changing topology.

## Custom transforms

Implement the two methods of the `Transform` protocol. `encode(state)` returns metadata as `bytes` and a NumPy payload. ConOps prepares a contiguous byte view for transport. `decode(meta_bytes, payload)` receives metadata and the payload bytes or memory view. Include whatever the decoder needs to recover the intended shape and dtype.

This example clips a floating-point array before transmission and delegates serialization to `Identity`.

```python
import numpy as np
from numpy.typing import NDArray

from conops.transform import Identity


class Clip:
    def __init__(self, bound: float) -> None:
        if not np.isfinite(bound) or bound <= 0:
            raise ValueError("bound must be finite and positive")
        self.bound = bound
        self.codec = Identity()

    def encode(self, state: NDArray) -> tuple[bytes, NDArray]:
        clipped = np.clip(state, -self.bound, self.bound)
        return self.codec.encode(clipped)

    def decode(self, meta_bytes: bytes, payload: bytes | memoryview) -> NDArray:
        return self.codec.decode(meta_bytes, payload)
```

Pass `transform=Clip(1.0)` to a network or an individual call. Keep decoding free of updates to sender-side history. Return distinct, stable payloads when preparing multiple neighbor states. With `copy=False`, an outstanding send can still reference a payload after the call returns. See [buffer ownership](network.md#buffer-ownership).
