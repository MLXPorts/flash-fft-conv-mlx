"""
Butterfly IFFT forward pass - MLX Metal implementation with bfloat16 precision.

Uses Metal's bfloat type (brain floating point 16-bit format):
- Real values: bfloat (bfloat16)
- Complex values: complex_bfloat_t (2 x bfloat = 4 bytes)

Translates the IFFT portion of csrc/flashfftconv/butterfly/butterfly_cuda.cu to Metal.
Uses stream chaining to avoid threadgroup memory limits (32KB max).

Phases:
1. Element-wise complex multiply: x * twiddles → acc
2. Matrix multiply: d_f * acc → extract real part only
"""

import mlx.core as mx
import mlx.nn as nn

# Metal kernel header with complex_bfloat_t definition
_HEADER = """#include <metal_stdlib>
using namespace metal;

// Complex bfloat16 type
struct complex_bfloat_t {
    bfloat real;
    bfloat imag;

    complex_bfloat_t() : real(0.0bf), imag(0.0bf) {}
    complex_bfloat_t(bfloat r, bfloat i) : real(r), imag(i) {}
};
"""

# Phase 1: Complex multiply x * twiddles
_SRC_CMUL = r"""
// params: [B, H, N, L]
uint B = params[0];
uint H = params[1];
uint N = params[2];
uint L = params[3];

uint tid = thread_position_in_grid.x;
uint total = B * H * N * L;

if (tid >= total) return;

uint b = tid / (H * N * L);
uint rem = tid % (H * N * L);
uint h = rem / (N * L);
uint rem2 = rem % (N * L);
uint n_idx = rem2 / L;
uint l_idx = rem2 % L;

// Read x real/imag - stored as [B, H, N, L, 2]
uint x_idx = tid * 2;
bfloat xr = x[x_idx];
bfloat xi = x[x_idx + 1];

// Read twiddle real/imag - stored as [H, N, L, 2]
uint tw_idx = (h * N * L + n_idx * L + l_idx) * 2;
bfloat tr = twiddles[tw_idx];
bfloat ti = twiddles[tw_idx + 1];

// Complex multiply: (a+bi)(c+di) = (ac-bd) + (ad+bc)i
bfloat real_part = xr * tr - xi * ti;
bfloat imag_part = xr * ti + xi * tr;

// Write to acc - stored as [B, H, N, L, 2]
uint acc_idx = tid * 2;
acc[acc_idx] = real_part;
acc[acc_idx + 1] = imag_part;
"""

# Phase 2: Matrix multiply d_f @ acc, extract real part
_SRC_MATMUL_REAL = r"""
// params: [B, H, N, L, t_step, has_gate]
uint B = params[0];
uint H = params[1];
uint N = params[2];
uint L = params[3];
uint t_step = params[4];
uint has_gate = params[5];

uint tid = thread_position_in_grid.x;
uint batch_offset = tid / (N * N);
uint local_idx = tid % (N * N);
uint row = local_idx / N;
uint col = local_idx % N;

if (batch_offset >= B * H) return;

uint b = batch_offset / H;
uint h = batch_offset % H;

// Accumulate real part: sum_k(d_f[row,k] * acc[k,col])
// Real part: (a+bi)(c+di) = (ac-bd)
bfloat sum = 0.0bf;

for (uint k = 0; k < N; k++) {
    // d_f is complex [N, N, 2] stored as [real, imag]
    uint df_idx = (row * N + k) * 2;
    bfloat dfr = d_f[df_idx];
    bfloat dfi = d_f[df_idx + 1];

    // acc is complex [B, H, N, L, 2] stored as [real, imag]
    uint acc_idx = ((b * H + h) * N * L + k * L + col) * 2;
    bfloat accr = acc[acc_idx];
    bfloat acci = acc[acc_idx + 1];

    // Real part: ac - bd
    sum += dfr * accr - dfi * acci;
}

// Write output (real part only)
uint out_idx = (b * H + h) * N * L + row * L + col;

if (has_gate) {
    sum *= out_gate[out_idx];
}

out[out_idx] = sum;
"""


class ButterflyIfftForwardBF16Metal(nn.Module):
    """
    Butterfly IFFT forward pass with bfloat16 precision (Metal kernels).

    Compiles Metal kernels once at initialization and reuses them.

    Complex values are represented as [..., 2] arrays where last dimension is [real, imag].
    Returns real part only.
    """
    def __init__(self, N=64):
        super().__init__()
        self.N = N

        # Compile kernels once - stored as instance variables
        self.kernel_cmul = mx.fast.metal_kernel(
            name="butterfly_ifft_cmul_bf16",
            input_names=["params", "x", "twiddles"],
            output_names=["acc"],
            header=_HEADER,
            source=_SRC_CMUL
        )

        self.kernel_matmul = mx.fast.metal_kernel(
            name="butterfly_ifft_matmul_real_bf16",
            input_names=["params", "d_f", "acc", "out_gate"],
            output_names=["out"],
            header=_HEADER,
            source=_SRC_MATMUL_REAL
        )

    def __call__(self, x, d_f, twiddles, out_gate=None):
        """
        Butterfly IFFT forward pass using stream-chained bfloat16 kernels.

        Computes: real( d_f @ (x * twiddles) )

        Args:
            x: Input tensor [B, H, N, L, 2] (complex as [real, imag], bfloat16)
            d_f: Diagonal factors [N, N, 2] (complex as [real, imag], bfloat16)
            twiddles: Twiddle factors [H, N, L, 2] (complex as [real, imag], bfloat16)
            out_gate: Optional gating tensor [B, H, N, L] (real, bfloat16)

        Returns:
            out: [B, H, N, L] (real values only, bfloat16)
        """
        # Use MLX scalars
        B = mx.array(x.shape[0], dtype=mx.uint32)
        H = mx.array(x.shape[1], dtype=mx.uint32)
        N_mx = mx.array(self.N, dtype=mx.uint32)
        L = mx.array(x.shape[3], dtype=mx.uint32)

        one = mx.array(1, dtype=mx.uint32)
        tpg = mx.array(256, dtype=mx.uint32)

        # Phase 1: Complex multiply x * twiddles
        params_cm = mx.stack([B, H, N_mx, L])

        total_cm = mx.multiply(mx.multiply(mx.multiply(B, H), N_mx), L)
        acc_size = mx.multiply(total_cm, mx.array(2, dtype=mx.uint32))  # complex = 2 values

        grid_cm = (mx.divide(mx.add(total_cm, mx.subtract(tpg, one)), tpg), one, one)
        tg_cm = (tpg, one, one)

        acc, = self.kernel_cmul(
            inputs=[params_cm, x.reshape(-1), twiddles.reshape(-1)],
            output_shapes=[(acc_size,)],
            output_dtypes=[mx.bfloat16],
            grid=grid_cm,
            threadgroup=tg_cm
        )

        # Phase 2: Matrix multiply d_f @ acc (extract real part)
        has_gate = mx.array(1 if out_gate is not None else 0, dtype=mx.uint32)

        # Create dummy out_gate if None
        if out_gate is None:
            out_gate_data = mx.ones((1,), dtype=mx.bfloat16)
        else:
            out_gate_data = out_gate.reshape(-1)

        params_mm = mx.stack([B, H, N_mx, L, mx.array(0, dtype=mx.uint32), has_gate])

        total_mm = mx.multiply(mx.multiply(B, H), mx.multiply(N_mx, N_mx))
        grid_mm = (mx.divide(mx.add(total_mm, mx.subtract(tpg, one)), tpg), one, one)
        tg_mm = (tpg, one, one)

        out_size = total_cm  # Real output only

        out, = self.kernel_matmul(
            inputs=[params_mm, d_f.reshape(-1), acc, out_gate_data],
            output_shapes=[(out_size,)],
            output_dtypes=[mx.bfloat16],
            grid=grid_mm,
            threadgroup=tg_mm
        )

        # Reshape output
        B_int = int(B.item())
        H_int = int(H.item())
        N_int = int(N_mx.item())
        L_int = int(L.item())

        out = out.reshape(B_int, H_int, N_int, L_int)

        return out


# Singleton instances
_BUTTERFLY_IFFT_BF16_METAL_64 = None
_BUTTERFLY_IFFT_BF16_METAL_32 = None


def butterfly_ifft_forward_bf16_metal(x, d_f, twiddles, out_gate=None, N=64):
    """
    Butterfly IFFT forward pass with bfloat16 precision (function API).

    Uses Metal bfloat type:
    - Real values: bfloat16
    - Complex values: complex_bfloat_t (2 x bfloat16)

    Computes: real( d_f @ (x * twiddles) )

    Args:
        x: Input tensor [B, H, N, L, 2] (complex [real, imag], bfloat16)
        d_f: Diagonal factors [N, N, 2] (complex [real, imag], bfloat16)
        twiddles: Twiddle factors [H, N, L, 2] (complex [real, imag], bfloat16)
        out_gate: Optional gating tensor [B, H, N, L] (real, bfloat16)
        N: Matrix size (32 or 64)

    Returns:
        out: [B, H, N, L] (real values only, bfloat16)
    """
    global _BUTTERFLY_IFFT_BF16_METAL_64, _BUTTERFLY_IFFT_BF16_METAL_32

    if N == 64:
        if _BUTTERFLY_IFFT_BF16_METAL_64 is None:
            _BUTTERFLY_IFFT_BF16_METAL_64 = ButterflyIfftForwardBF16Metal(N=64)
        return _BUTTERFLY_IFFT_BF16_METAL_64(x, d_f, twiddles, out_gate=out_gate)
    elif N == 32:
        if _BUTTERFLY_IFFT_BF16_METAL_32 is None:
            _BUTTERFLY_IFFT_BF16_METAL_32 = ButterflyIfftForwardBF16Metal(N=32)
        return _BUTTERFLY_IFFT_BF16_METAL_32(x, d_f, twiddles, out_gate=out_gate)
    else:
        module = ButterflyIfftForwardBF16Metal(N=N)
        return module(x, d_f, twiddles, out_gate=out_gate)
