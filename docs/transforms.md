# Data transforms

[Quick start](../README.md#quick-start) · [Network guide](network.md) · [Buffer ownership](network.md#buffer-ownership)

A transform controls what a node sends and how the receiver reconstructs an array. Use it to change precision, add noise, or define a custom representation. Import the built-in transforms from `conops.transform`.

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

q8 = UniformQuantize(dtype="int8")
q16 = UniformQuantize(dtype="int16")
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

## Built-in transforms

The examples below use floating-point input arrays. The `dtype` of a quantizer selects its transmitted integer representation. Decoding reconstructs values in the source dtype, so casting back to that dtype does not recover lost precision.

| Transform | Encoding and reconstruction |
|---|---|
| `Identity()` | Preserve the values, shape and dtype. Decoding can return a view of the payload. |
| `UniformQuantize(dtype="int8")` | Set one symmetric scale from the maximum absolute value of the array and round to the nearest level. |
| `BlockUniformQuantize(block_size=256, dtype="int8")` | Flatten the array and use a separate scale per block. Restore the original shape on decode. |
| `FixedUniformQuantize(step, dtype="int16")` | Round on a fixed grid. Raise `OverflowError` if a rounded value exceeds the available symmetric range. |
| `StochasticQuantize(dtype="int8")` | Use a dynamic scale and randomly round each value to one of the two neighboring levels. |
| `DitheredQuantize(step, dtype="int16")` | Add uniform dither before rounding and transmit its seed so the decoder can subtract the same dither. Out-of-range values raise `OverflowError`. |
| `SignQuantize()` | Send signs and a shared mean absolute value. Zero maps to the positive sign. |
| `GaussianNoise(loc=0.0, scale=1.0)` | Add Gaussian noise during encoding. |
| `DPMechanism(epsilon, sensitivity)` | Add Laplace noise with scale `sensitivity / epsilon` during encoding. |
| `DPQuantize(epsilon, bound)` | Clip each element to a public bound and transmit a randomized sign. The encoder divides the per-array budget across elements. |

### Choosing a quantizer

Start with `UniformQuantize` when you want a predictable payload size. For a float64 array with 200,000 elements, the raw payload takes 1,600,000 bytes. Int16 uses 400,000 bytes and int8 uses 200,000 bytes, before metadata and framing.

If a few large entries dominate the scale, try `BlockUniformQuantize`. Smaller blocks let each scale follow the local magnitude more closely, but add more metadata. When the numerical range is known in advance, a fixed step makes the quantization grid consistent across exchanges.

Both sign-based transforms store each sign in one int8 byte. The current implementation does not pack eight signs into one byte.

### Measuring encoded size

Inspect a representative array outside the training loop with a separate transform instance. Calling `encode()` can draw random numbers or advance internal state.

```python
import numpy as np

from conops.transform import BlockUniformQuantize

x = np.linspace(-1.0, 1.0, 200_000, dtype=np.float64)
q = BlockUniformQuantize(block_size=256, dtype="int8")
meta, payload = q.encode(x)

print("Input bytes", x.nbytes)
print("Payload bytes", payload.nbytes)
print("Metadata bytes", len(meta))
print("Encoded bytes", len(meta) + payload.nbytes)
```

For the current DATA format, add 13 bytes for the type, exchange ID and metadata length when checking [message limits](network.md#message-limits). The outer four-byte length prefix is separate.

## Local reconstruction

`exchange_with_local()` encodes the outgoing state once and decodes that same metadata and payload locally. It returns `(local, received)`. The dictionary contains neighbor IDs only. A deterministic decoder reconstructs the same values locally and remotely, even if encoding uses random rounding.

For example, an algorithm that tracks compressed updates can advance its local estimate with the exact increment sent to its neighbors.

```python
from conops.transform import StochasticQuantize

q = StochasticQuantize(dtype="int8")
delta = x - estimate
local_delta, peer_deltas = network.exchange_with_local(delta, transform=q, timeout=30)
estimate = estimate + local_delta
```

Re-encoding `delta` could sample a different increment. Use `peer_deltas` to update neighbor estimates according to your algorithm. The network does not maintain those estimates.

`laplacian()` uses the original local state. For [weighted aggregation](network.md#weighted-aggregation), the application chooses the local term. If the local term must also be quantized or perturbed, compute the combination yourself from `local` and `received`.

## Noise and privacy experiments

`exchange()` and `exchange_with_local()` send one encoded payload to all neighbors. With `GaussianNoise`, all neighbors receive the same realization of the sender's noise. To simulate independent draws for each outgoing edge, call `neighborwise_exchange()` with a transform that samples on each encoding.

```python
from conops.transform import GaussianNoise

noise = GaussianNoise(scale=0.01)
states = {nbr: x for nbr in network.neighbors}
received = network.neighborwise_exchange(states, transform=noise, timeout=30)
```

Use floating-point arrays for additive noise. The implementation casts noise to the input dtype, so integer arrays can truncate it.

Adding noise alone does not establish a privacy guarantee for a training run. For `DPMechanism`, justify the sensitivity under your adjacency definition. For `DPQuantize`, use a nonempty finite array with public shape and dtype, and choose a positive public bound independently of the private sample. Large arrays or small budgets can yield very noisy reconstructions. Account for repeated releases, including independently encoded messages to different neighbors. ConOps does not track a cumulative privacy budget.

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
