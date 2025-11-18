"""
Butterfly IFFT padded forward pass - MLX Metal implementation.

Translates csrc/flashfftconv/butterfly/butterfly_padded_ifft_cuda.cu to Metal.
Uses stream chaining per timestep.

CUDA algorithm (per timestep):
1. Load x_real, x_imag from input
2. Complex multiply: temp = (x_real + j*x_imag) * (tw_real + j*tw_imag)
3. Complex matmul, extract real only: real(d_f @ temp) = (d_f_real @ temp_real - d_f_imag @ temp_imag)
4. Write with padding check (only write if idx < M/2)

Metal phases per timestep:
1. Complex element-wise multiply: x * twiddles → temp
2. Matrix multiply for real part only: d_f @ temp → out_real
3. Copy with padding
"""

import mlx.core as mx
import mlx.nn as nn

# Metal kernel header
_HEADER = """#include <metal_stdlib>
using namespace metal;
"""

# Phase 1: Complex element-wise multiply
# (tw_real + j*tw_imag) * (x_real + j*x_imag) → (temp_real, temp_imag)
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
uint x_idx = b * H * N * L + h * N * L + n * L + t_step;
uint tw_idx = h * N * L + n * L + t_step;

// Complex multiply: (tw_real + j*tw_imag) * (x_real + j*x_imag)
float xr = x_real[x_idx];
float xi = x_imag[x_idx];
float twr = twiddles_real[tw_idx];
float twi = twiddles_imag[tw_idx];

temp_real[tid] = twr * xr - twi * xi;
temp_imag[tid] = twr * xi + twi * xr;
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
float acc = 0.0f;

for (uint k = 0; k < N; k++) {
    uint d_f_idx = row * N + k;
    uint temp_idx = b * H * N + h * N + k;

    float dfr = d_f_real[d_f_idx];
    float dfi = d_f_imag[d_f_idx];
    float tr = temp_real[temp_idx];
    float ti = temp_imag[temp_idx];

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
float val = out_real[in_idx];

// Apply gating if present
if (gate_flag) {
    uint gate_idx = b * H * M + h * M + out_pos;
    val *= out_gate[gate_idx];
}

// Write to final output
uint final_idx = b * H * M + h * M + out_pos;
final_out[final_idx] = val;
"""


class ButterflyIfftPaddedForward(nn.Module):
    """
    Butterfly IFFT padded forward pass as nn.Module.

    Handles variable-length sequences with padding.
    Returns real part only.
    """
    def __init__(self, N=64):
        super().__init__()
        self.N = N

        # Compile Metal kernels once
        self.kernel_cmul = mx.fast.metal_kernel(
            name="butterfly_ifft_padded_cmul",
            input_names=["params", "x_real", "x_imag", "twiddles_real", "twiddles_imag"],
            output_names=["temp_real", "temp_imag"],
            header=_HEADER,
            source=_SRC_CMUL
        )

        self.kernel_matmul = mx.fast.metal_kernel(
            name="butterfly_ifft_padded_matmul",
            input_names=["params", "d_f_real", "d_f_imag", "temp_real", "temp_imag"],
            output_names=["out_real"],
            header=_HEADER,
            source=_SRC_MATMUL_REAL
        )

        self.kernel_copy = mx.fast.metal_kernel(
            name="butterfly_ifft_padded_copy",
            input_names=["params", "out_real", "out_gate"],
            output_names=["final_out"],
            header=_HEADER,
            source=_SRC_COPY_PADDED
        )

    def __call__(self, x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M, out_gate=None):
        """
        Butterfly IFFT padded forward pass.

        Args:
            x_real: Real part [B, H, N, L]
            x_imag: Imag part [B, H, N, L]
            d_f: Diagonal factors [N, N] (complex64)
            twiddle_factors_real: Real part [H, N, L]
            twiddle_factors_imag: Imag part [H, N, L]
            M: Padded output sequence length
            out_gate: Optional gating [B, H, M]

        Returns:
            out: Real part only [B, H, M]
        """
        B, H, N, L = x_real.shape

        # Split d_f into real and imag
        d_f_real = mx.real(d_f)
        d_f_imag = mx.imag(d_f)

        # MLX scalars
        B_mx = mx.array(B, dtype=mx.uint32)
        H_mx = mx.array(H, dtype=mx.uint32)
        N_mx = mx.array(N, dtype=mx.uint32)
        L_mx = mx.array(L, dtype=mx.uint32)
        M_mx = mx.array(M, dtype=mx.uint32)

        one = mx.array(1, dtype=mx.uint32)
        tpg = mx.array(256, dtype=mx.uint32)

        # Allocate output
        final_out = mx.zeros((B, H, M), dtype=mx.float32)

        # Process each timestep
        for t in range(L):
            t_step = mx.array(t, dtype=mx.uint32)

            # Phase 1: Complex multiply
            params_cm = mx.stack([B_mx, H_mx, N_mx, L_mx, t_step])

            temp_size = mx.multiply(mx.multiply(B_mx, H_mx), N_mx)
            total_cm = temp_size
            grid_cm = (mx.divide(mx.add(total_cm, mx.subtract(tpg, one)), tpg), one, one)
            tg_cm = (tpg, one, one)

            temp_real, temp_imag = self.kernel_cmul(
                inputs=[params_cm, x_real.reshape(-1), x_imag.reshape(-1),
                       twiddle_factors_real.reshape(-1), twiddle_factors_imag.reshape(-1)],
                output_shapes=[(temp_size,), (temp_size,)],
                output_dtypes=[mx.float32, mx.float32],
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
                inputs=[params_mm, d_f_real.reshape(-1), d_f_imag.reshape(-1), temp_real, temp_imag],
                output_shapes=[(out_size,)],
                output_dtypes=[mx.float32],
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

            gate_input = out_gate.reshape(-1) if out_gate is not None else mx.zeros((1,), dtype=mx.float32)

            final_out_step, = self.kernel_copy(
                inputs=[params_copy, out_real, gate_input],
                output_shapes=[(mx.multiply(mx.multiply(B_mx, H_mx), M_mx),)],
                output_dtypes=[mx.float32],
                grid=grid_copy,
                threadgroup=tg_copy
            )

            # Accumulate into final output
            final_out_step = final_out_step.reshape(B, H, M)
            final_out = mx.add(final_out, final_out_step)

        return final_out


# Singleton instances
_BUTTERFLY_IFFT_PADDED_64 = None
_BUTTERFLY_IFFT_PADDED_32 = None


def butterfly_ifft_padded_forward(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M, out_gate=None):
    """
    Butterfly IFFT padded forward pass (function API).

    Args:
        x_real: Real part [B, H, N, L]
        x_imag: Imag part [B, H, N, L]
        d_f: Diagonal factors [N, N] (complex64)
        twiddle_factors_real: Twiddle real [H, N, L]
        twiddle_factors_imag: Twiddle imag [H, N, L]
        M: Padded output sequence length
        out_gate: Optional gating [B, H, M]

    Returns:
        out: Real part only [B, H, M]
    """
    global _BUTTERFLY_IFFT_PADDED_64, _BUTTERFLY_IFFT_PADDED_32

    N = x_real.shape[2]

    if N == 64:
        if _BUTTERFLY_IFFT_PADDED_64 is None:
            _BUTTERFLY_IFFT_PADDED_64 = ButterflyIfftPaddedForward(N=64)
        return _BUTTERFLY_IFFT_PADDED_64(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M, out_gate)
    elif N == 32:
        if _BUTTERFLY_IFFT_PADDED_32 is None:
            _BUTTERFLY_IFFT_PADDED_32 = ButterflyIfftPaddedForward(N=32)
        return _BUTTERFLY_IFFT_PADDED_32(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M, out_gate)
    else:
        module = ButterflyIfftPaddedForward(N=N)
        return module(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M, out_gate)
