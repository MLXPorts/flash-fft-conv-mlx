# MLX Kernel Reference Files

These are reference implementations from working MLX projects to guide the flash-fft-conv translation.

## Files

### `reference_fft_conv_streamed.py`
**Source:** m2-bert-mlx
**Shows:**
- 4-phase streaming FFT convolution (split at barrier boundaries)
- Compile-once kernel caching pattern (`_KERNELS` dict)
- Stream chaining with `mx.new_stream()` and `with mx.stream(s):`
- Header/source split for Metal kernels
- Double-double precision helpers (float2-based `dd2_*`, `cdd2_mul`)
- Core FFT implementation (`fft_inplace_global_table`)
- Twiddle factor computation in Metal
- Parameter passing via buffers to avoid recompilation

### `reference_gemm.py`
**Source:** xLSTM-metal
**Shows:**
- 2D tiled matrix multiply with threadgroup memory
- Cooperative loads with barriers
- Bank conflict avoidance (padding)
- Device-aware tile size selection
- Double-buffering pattern (optional)
- Grid/threadgroup sizing for 2D operations

### `reference_backward_vjp_pattern.py`
**Source:** xLSTM-metal
**Shows:**
- `@mx.custom_function` decorator for forward pass
- `.vjp` decorator for backward pass (gradients)
- Saving intermediate values for backward
- Multiple kernels for gradient computation
- How to wire up PyTorch-style autograd in MLX

## Usage

These files are NOT part of the flash-fft-conv implementation. They are reference material to copy patterns from when implementing:

1. Monarch matrix operations (use GEMM patterns)
2. FFT forward/backward kernels (use FFT streaming patterns)
3. Training support (use backward/VJP patterns)

## Key Patterns to Reuse

### Compile Once
```python
_KERNELS = {}
def _get_kernel(name):
    if name not in _KERNELS:
        _KERNELS[name] = mx.fast.metal_kernel(...)
    return _KERNELS[name]
```

### Stream Chaining
```python
streams = [mx.new_stream(mx.gpu) for _ in range(num_streams)]
with mx.stream(streams[i]):
    result = kernel(...)
mx.synchronize()
```

### Backward Pass
```python
@mx.custom_function
def forward(x, w):
    return kernel(...)

@forward.vjp
def forward_vjp(primals, cotangents, outputs):
    x, w = primals
    dout, = cotangents
    dx = backward_kernel(...)
    return dx, dw
```

### Parameter Buffers
```python
# Avoid recompilation - pass shapes as buffers
params = mx.array([B, C, L, N], dtype=mx.uint32)
result = kernel(inputs=[x, params], ...)
```
