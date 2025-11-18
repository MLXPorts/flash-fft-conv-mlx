"""
Butterfly IFFT padded forward pass - MLX Metal implementation with bbfloat16 precision.

This version matches CUDA precision exactly:
- Real values: bfloat (bbfloat16)
- Complex values: complex_bfloat_t (2 x bfloat16 = 4 bytes)

Translates csrc/flashfftconv/butterfly/butterfly_padded_ifft_cuda.cu to Metal.
Uses stream chaining per timestep.

CUDA algorithm (per timestep):
1. Load x (complex) from input
2. Complex multiply: temp = x * twiddles
3. Complex matmul, extract real only: real(d_f @ temp)
4. Write with padding check (only write if idx < M/2)

Metal phases per timestep:
1. Complex element-wise multiply: x * twiddles → temp
2. Matrix multiply for real part only: d_f @ temp → out_real
3. Copy with padding
"""

import mlx.core as mx
import mlx.nn as nn

# Metal kernel header with complex_bfloat_t definition
_HEADER = """#include <metal_stdlib>
using namespace metal;

// Complex half-precision type matching CUDA's complex_bfloat_t
struct complex_bfloat_t {
    bfloat real;
    bfloat imag;

    complex_bfloat_t() : real(0.0bf), imag(0.0bf) {}
    complex_bfloat_t(bfloat r, bfloat i) : real(r), imag(i) {}
};
"""

# Phase 1: Complex element-wise multiply
# (tw + j*tw_i) * (x + j*x_i) → (temp_real, temp_imag)
_SRC_CMUL = r"""
// params: [B, H, N, L, t_step]
uint B = params[0];
uint H = params[1];
uint N = params[2];
uint L = params[3];
uint t_step = params[4];

uint tid = thread_position_in_grid.x;
uint total = B * H * N;
if (tid >= total) return;

// Decode indices
uint b = tid / (H * N);
uint rem = tid % (H * N);
uint h = rem / N;
uint n = rem % N;

// Input indices for this timestep
// x is stored as [B, H, N, L, 2]
uint x_idx = (b * H * N * L + h * N * L + n * L + t_step) * 2;
bfloat xr = x[x_idx];
bfloat xi = x[x_idx + 1];

// Twiddles stored as [H, N, L, 2]
uint tw_idx = (h * N * L + n * L + t_step) * 2;
bfloat twr = twiddles[tw_idx];
bfloat twi = twiddles[tw_idx + 1];

// Complex multiply: (twr + j*twi) * (xr + j*xi)
bfloat temp_r = twr * xr - twi * xi;
bfloat temp_i = twr * xi + twi * xr;

// Write to temp buffer as [B, H, N, 2]
uint out_idx = tid * 2;
temp[out_idx] = temp_r;
temp[out_idx + 1] = temp_i;
"""

# Phase 2: Matrix multiply, extract real part only
# Real part of complex matmul: ac - bd
# where (a + j*b) = d_f, (c + j*d) = temp
_SRC_MATMUL_REAL = r"""
// params: [B, H, N]
uint B = params[0];
uint H = params[1];
uint N = params[2];

uint tid = thread_position_in_grid.x;
uint total = B * H * N;
if (tid >= total) return;

// Decode which output element this thread computes
uint b = tid / (H * N);
uint rem = tid % (H * N);
uint h = rem / N;
uint row = rem % N;

// Compute: out_real[b,h,row] = sum_k(d_f_real[row,k] * temp_real[b,h,k] - d_f_imag[row,k] * temp_imag[b,h,k])
bfloat acc = 0.0bf;

for (uint k = 0; k < N; k++) {
    // d_f is stored as [N, N, 2]
    uint d_f_idx = (row * N + k) * 2;
    bfloat dfr = d_f[d_f_idx];
    bfloat dfi = d_f[d_f_idx + 1];

    // temp is stored as [B, H, N, 2]
    uint temp_idx = (b * H * N + h * N + k) * 2;
    bfloat tr = temp[temp_idx];
    bfloat ti = temp[temp_idx + 1];

    // Real part: ac - bd
    acc += dfr * tr - dfi * ti;
}

out_real[tid] = acc;
"""

# Phase 3: Copy to final output with padding
_SRC_COPY_PADDED = r"""
// params: [B, H, N, L, M, t_step, gate_flag]
uint B = params[0];
uint H = params[1];
uint N = params[2];
uint L = params[3];
uint M = params[4];
uint t_step = params[5];
uint gate_flag = params[6];

uint tid = thread_position_in_grid.x;
uint max_idx = M / 2;

// Each thread handles one output position
uint b = tid / (H * max_idx);
uint rem = tid % (H * max_idx);
uint h = rem / max_idx;
uint out_pos = rem % max_idx;

if (b >= B) return;

// Map output position to input position
// Output is flattened [B, H, M]
// Need to map back to which N index and L index
uint n_idx = out_pos / L;
uint l_idx = out_pos % L;

if (n_idx >= N || l_idx != t_step) return;

// Read from out_real buffer
uint in_idx = b * H * N + h * N + n_idx;
bfloat val = out_real[in_idx];

// Apply gating if present
if (gate_flag) {
    uint gate_idx = b * H * M + h * M + out_pos;
    val *= out_gate[gate_idx];
}

// Write to final output
uint final_idx = b * H * M + h * M + out_pos;
final_out[final_idx] = val;
"""


class ButterflyIfftPaddedForwardBF16Metal(nn.Module):
    """
    Butterfly IFFT padded forward pass with bbfloat16 precision (matching CUDA).

    Handles variable-length sequences with padding.
    Complex values are represented as [..., 2] arrays where last dimension is [real, imag].
    Returns real part only.
    """
    def __init__(self, N=64):
        super().__init__()
        self.N = N

        # Compile Metal kernels once
        self.kernel_cmul = mx.fast.metal_kernel(
            name="butterfly_ifft_padded_cmul_bf16_metal",
            input_names=["params", "x", "twiddles"],
            output_names=["temp"],
            header=_HEADER,
            source=_SRC_CMUL
        )

        self.kernel_matmul = mx.fast.metal_kernel(
            name="butterfly_ifft_padded_matmul_bf16_metal",
            input_names=["params", "d_f", "temp"],
            output_names=["out_real"],
            header=_HEADER,
            source=_SRC_MATMUL_REAL
        )

        self.kernel_copy = mx.fast.metal_kernel(
            name="butterfly_ifft_padded_copy_bf16_metal",
            input_names=["params", "out_real", "out_gate"],
            output_names=["final_out"],
            header=_HEADER,
            source=_SRC_COPY_PADDED
        )

    def __call__(self, x, d_f, twiddles, M, out_gate=None):
        """
        Butterfly IFFT padded forward pass using stream-chained bfloat16 kernels.

        Computes: real( d_f @ (x * twiddles) ) with padding

        Args:
            x: Input [B, H, N, L, 2] (complex as [real, imag], bfloat16)
            d_f: Diagonal factors [N, N, 2] (complex as [real, imag], bfloat16)
            twiddles: Twiddle factors [H, N, L, 2] (complex as [real, imag], bfloat16)
            M: Padded output sequence length
            out_gate: Optional gating [B, H, M] (real, bfloat16)

        Returns:
            out: Real part only [B, H, M] (bfloat16)
        """
        B, H, N, L, _ = x.shape  # Last dim is 2 for [real, imag]

        # MLX scalars
        B_mx = mx.array(B, dtype=mx.uint32)
        H_mx = mx.array(H, dtype=mx.uint32)
        N_mx = mx.array(N, dtype=mx.uint32)
        L_mx = mx.array(L, dtype=mx.uint32)
        M_mx = mx.array(M, dtype=mx.uint32)

        one = mx.array(1, dtype=mx.uint32)
        tpg = mx.array(256, dtype=mx.uint32)

        # Allocate output
        final_out = mx.zeros((B, H, M), dtype=mx.bfloat16)

        # Process each timestep
        for t in range(L):
            t_step = mx.array(t, dtype=mx.uint32)

            # Phase 1: Complex multiply
            params_cm = mx.stack([B_mx, H_mx, N_mx, L_mx, t_step])

            temp_size = mx.multiply(mx.multiply(B_mx, H_mx), N_mx)
            temp_size_complex = mx.multiply(temp_size, mx.array(2, dtype=mx.uint32))  # complex = 2 values
            total_cm = temp_size
            grid_cm = (mx.divide(mx.add(total_cm, mx.subtract(tpg, one)), tpg), one, one)
            tg_cm = (tpg, one, one)

            temp, = self.kernel_cmul(
                inputs=[params_cm, x.reshape(-1), twiddles.reshape(-1)],
                output_shapes=[(temp_size_complex,)],
                output_dtypes=[mx.bfloat16],
                grid=grid_cm,
                threadgroup=tg_cm
            )

            # Phase 2: Matrix multiply, extract real
            params_mm = mx.stack([B_mx, H_mx, N_mx])

            out_size = temp_size
            total_mm = out_size
            grid_mm = (mx.divide(mx.add(total_mm, mx.subtract(tpg, one)), tpg), one, one)
            tg_mm = (tpg, one, one)

            out_real, = self.kernel_matmul(
                inputs=[params_mm, d_f.reshape(-1), temp],
                output_shapes=[(out_size,)],
                output_dtypes=[mx.bfloat16],
                grid=grid_mm,
                threadgroup=tg_mm
            )

            # Phase 3: Copy with padding
            gate_flag = mx.array(1 if out_gate is not None else 0, dtype=mx.uint32)
            params_copy = mx.stack([B_mx, H_mx, N_mx, L_mx, M_mx, t_step, gate_flag])

            max_idx = M // 2
            copy_size = mx.multiply(mx.multiply(B_mx, H_mx), mx.array(max_idx, dtype=mx.uint32))
            total_copy = copy_size
            grid_copy = (mx.divide(mx.add(total_copy, mx.subtract(tpg, one)), tpg), one, one)
            tg_copy = (tpg, one, one)

            gate_input = out_gate.reshape(-1) if out_gate is not None else mx.zeros((1,), dtype=mx.bfloat16)

            final_out_step, = self.kernel_copy(
                inputs=[params_copy, out_real, gate_input],
                output_shapes=[(mx.multiply(mx.multiply(B_mx, H_mx), M_mx),)],
                output_dtypes=[mx.bfloat16],
                grid=grid_copy,
                threadgroup=tg_copy
            )

            # Accumulate into final output
            final_out_step = final_out_step.reshape(B, H, M)
            final_out = mx.add(final_out, final_out_step)

        return final_out


# Singleton instances
_BUTTERFLY_IFFT_PADDED_BF16Metal_64 = None
_BUTTERFLY_IFFT_PADDED_BF16Metal_32 = None


def butterfly_ifft_padded_forward_bf16_metal(x, d_f, twiddles, M, out_gate=None, N=64):
    """
    Butterfly IFFT padded forward pass with bbfloat16 precision (function API).

    Matches CUDA precision exactly:
    - Real values: bfloat16
    - Complex values: complex_bfloat_t (2 x bfloat16)

    Computes: real( d_f @ (x * twiddles) ) with padding

    Args:
        x: Input [B, H, N, L, 2] (complex [real, imag], bfloat16)
        d_f: Diagonal factors [N, N, 2] (complex [real, imag], bfloat16)
        twiddles: Twiddle factors [H, N, L, 2] (complex [real, imag], bfloat16)
        M: Padded output sequence length
        out_gate: Optional gating [B, H, M] (real, bfloat16)
        N: Matrix size (32 or 64)

    Returns:
        out: Real part only [B, H, M] (bfloat16)
    """
    global _BUTTERFLY_IFFT_PADDED_BF16Metal_64, _BUTTERFLY_IFFT_PADDED_BF16Metal_32

    if N == 64:
        if _BUTTERFLY_IFFT_PADDED_BF16Metal_64 is None:
            _BUTTERFLY_IFFT_PADDED_BF16Metal_64 = ButterflyIfftPaddedForwardBF16Metal(N=64)
        return _BUTTERFLY_IFFT_PADDED_BF16Metal_64(x, d_f, twiddles, M, out_gate)
    elif N == 32:
        if _BUTTERFLY_IFFT_PADDED_BF16Metal_32 is None:
            _BUTTERFLY_IFFT_PADDED_BF16Metal_32 = ButterflyIfftPaddedForwardBF16Metal(N=32)
        return _BUTTERFLY_IFFT_PADDED_BF16Metal_32(x, d_f, twiddles, M, out_gate)
    else:
        module = ButterflyIfftPaddedForwardBF16Metal(N=N)
        return module(x, d_f, twiddles, M, out_gate)
