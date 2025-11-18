"""
Butterfly padded forward pass - MLX Metal implementation.

Translates csrc/flashfftconv/butterfly/butterfly_padded_cuda.cu to Metal.
Uses stream chaining per timestep.

CUDA algorithm (per timestep):
1. Load x with padding check (idx < M/2)
2. Apply optional gating
3. Complex matmul: d_f @ x → acc
4. Element-wise complex multiply: acc * twiddles → out
5. Write separate real/imag outputs

Metal phases per timestep:
1. Load and gate x with padding → x_gated
2. Matrix multiply: d_f @ x_gated → acc
3. Complex multiply: acc * twiddles → (out_real, out_imag)
"""

import mlx.core as mx
import mlx.nn as nn

# Metal kernel header
_HEADER = """#include <metal_stdlib>
using namespace metal;
"""

# Phase 1: Load x with padding check and optional gating
_SRC_LOAD_GATED = r"""
// params: [B, H, N, M, t_step, has_gate]
uint B = params[0];
uint H = params[1];
uint N = params[2];
uint M = params[3];
uint t_step = params[4];
uint has_gate = params[5];

uint tid = thread_position_in_grid.x;
uint total = B * H * N;
if (tid >= total) return;

// Decode indices
uint b = tid / (H * N);
uint rem = tid % (H * N);
uint h = rem / N;
uint n = rem % N;

// Input index with padding check
uint max_idx = M / 2;
uint input_idx = b * H * M + h * M + n * M + t_step;

float val = 0.0f;
if (n < max_idx && t_step < M) {
    val = x[input_idx];

    // Apply gating if present
    if (has_gate) {
        val *= x_gate[input_idx];
    }
}

x_gated[tid] = val;
"""

# Phase 2: Complex matrix multiply d_f @ x_gated
_SRC_MATMUL = r"""
// params: [B, H, N]
uint B = params[0];
uint H = params[1];
uint N = params[2];

uint tid = thread_position_in_grid.x;
uint total = B * H * N;
if (tid >= total) return;

// Decode which output element
uint b = tid / (H * N);
uint rem = tid % (H * N);
uint h = rem / N;
uint row = rem % N;

// Complex matmul: sum_k(d_f[row,k] * x_gated[b,h,k])
float acc_real = 0.0f;
float acc_imag = 0.0f;

for (uint k = 0; k < N; k++) {
    uint d_f_idx = row * N + k;
    uint x_idx = b * H * N + h * N + k;

    float df_r = d_f_real[d_f_idx];
    float df_i = d_f_imag[d_f_idx];
    float x_val = x_gated[x_idx];

    acc_real += df_r * x_val;
    acc_imag += df_i * x_val;
}

acc_real_out[tid] = acc_real;
acc_imag_out[tid] = acc_imag;
"""

# Phase 3: Element-wise complex multiply with twiddles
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

// Read accumulator
float acc_r = acc_real[tid];
float acc_i = acc_imag[tid];

// Read twiddle
uint tw_idx = h * N * L + n * L + t_step;
float tw_r = twiddles_real[tw_idx];
float tw_i = twiddles_imag[tw_idx];

// Complex multiply: (acc_r + j*acc_i) * (tw_r + j*tw_i)
float out_r = acc_r * tw_r - acc_i * tw_i;
float out_i = acc_r * tw_i + acc_i * tw_r;

// Write to output at correct position
uint out_idx = b * H * N * L + h * N * L + n * L + t_step;
out_real[out_idx] = out_r;
out_imag[out_idx] = out_i;
"""


class ButterflyPaddedForward(nn.Module):
    """
    Butterfly padded forward pass as nn.Module.

    Handles variable-length sequences with padding.
    Returns separate real/imag outputs.
    """
    def __init__(self, N=64):
        super().__init__()
        self.N = N

        # Compile Metal kernels once
        self.kernel_load = mx.fast.metal_kernel(
            name="butterfly_padded_load",
            input_names=["params", "x", "x_gate"],
            output_names=["x_gated"],
            header=_HEADER,
            source=_SRC_LOAD_GATED
        )

        self.kernel_matmul = mx.fast.metal_kernel(
            name="butterfly_padded_matmul",
            input_names=["params", "d_f_real", "d_f_imag", "x_gated"],
            output_names=["acc_real_out", "acc_imag_out"],
            header=_HEADER,
            source=_SRC_MATMUL
        )

        self.kernel_cmul = mx.fast.metal_kernel(
            name="butterfly_padded_cmul",
            input_names=["params", "acc_real", "acc_imag", "twiddles_real", "twiddles_imag"],
            output_names=["out_real", "out_imag"],
            header=_HEADER,
            source=_SRC_CMUL
        )

    def __call__(self, x, d_f, twiddle_factors_real, twiddle_factors_imag, M, x_gate=None):
        """
        Butterfly padded forward pass.

        Args:
            x: Input [B, H, M] (real values, padded input sequence)
            d_f: Diagonal factors [N, N] (complex64)
            twiddle_factors_real: Real part [H, N, L]
            twiddle_factors_imag: Imag part [H, N, L]
            M: Input sequence length (with padding)
            x_gate: Optional gating [B, H, M]

        Returns:
            tuple: (out_real, out_imag) each [B, H, N, L]
        """
        B, H, M_input = x.shape
        _, N, L = twiddle_factors_real.shape

        # Split d_f into real and imag
        d_f_real = mx.real(d_f)
        d_f_imag = mx.imag(d_f)

        # MLX scalars
        B_mx = mx.array(B, dtype=mx.uint32)
        H_mx = mx.array(H, dtype=mx.uint32)
        N_mx = mx.array(self.N, dtype=mx.uint32)
        L_mx = mx.array(L, dtype=mx.uint32)
        M_mx = mx.array(M, dtype=mx.uint32)

        one = mx.array(1, dtype=mx.uint32)
        tpg = mx.array(256, dtype=mx.uint32)

        # Allocate final output
        out_real_final = mx.zeros((B, H, N, L), dtype=mx.float32)
        out_imag_final = mx.zeros((B, H, N, L), dtype=mx.float32)

        # Process each timestep
        for t in range(L):
            t_step = mx.array(t, dtype=mx.uint32)

            # Phase 1: Load and gate
            has_gate = mx.array(1 if x_gate is not None else 0, dtype=mx.uint32)
            params_load = mx.stack([B_mx, H_mx, N_mx, M_mx, t_step, has_gate])

            gate_input = x_gate.reshape(-1) if x_gate is not None else mx.zeros((1,), dtype=mx.float32)

            load_size = mx.multiply(mx.multiply(B_mx, H_mx), N_mx)
            total_load = load_size
            grid_load = (mx.divide(mx.add(total_load, mx.subtract(tpg, one)), tpg), one, one)
            tg_load = (tpg, one, one)

            x_gated, = self.kernel_load(
                inputs=[params_load, x.reshape(-1), gate_input],
                output_shapes=[(load_size,)],
                output_dtypes=[mx.float32],
                grid=grid_load,
                threadgroup=tg_load
            )

            # Phase 2: Matrix multiply
            params_mm = mx.stack([B_mx, H_mx, N_mx])

            mm_size = load_size
            total_mm = mm_size
            grid_mm = (mx.divide(mx.add(total_mm, mx.subtract(tpg, one)), tpg), one, one)
            tg_mm = (tpg, one, one)

            acc_real, acc_imag = self.kernel_matmul(
                inputs=[params_mm, d_f_real.reshape(-1), d_f_imag.reshape(-1), x_gated],
                output_shapes=[(mm_size,), (mm_size,)],
                output_dtypes=[mx.float32, mx.float32],
                grid=grid_mm,
                threadgroup=tg_mm
            )

            # Phase 3: Complex multiply with twiddles
            params_cm = mx.stack([B_mx, H_mx, N_mx, L_mx, t_step])

            cm_size = mm_size
            total_cm = cm_size
            grid_cm = (mx.divide(mx.add(total_cm, mx.subtract(tpg, one)), tpg), one, one)
            tg_cm = (tpg, one, one)

            out_size_full = mx.multiply(mx.multiply(mx.multiply(B_mx, H_mx), N_mx), L_mx)

            out_r, out_i = self.kernel_cmul(
                inputs=[params_cm, acc_real, acc_imag,
                       twiddle_factors_real.reshape(-1), twiddle_factors_imag.reshape(-1)],
                output_shapes=[(out_size_full,), (out_size_full,)],
                output_dtypes=[mx.float32, mx.float32],
                grid=grid_cm,
                threadgroup=tg_cm
            )

            # Reshape and accumulate
            out_r = out_r.reshape(B, H, N, L)
            out_i = out_i.reshape(B, H, N, L)

            out_real_final = mx.add(out_real_final, out_r)
            out_imag_final = mx.add(out_imag_final, out_i)

        return out_real_final, out_imag_final


# Singleton instances
_BUTTERFLY_PADDED_64 = None
_BUTTERFLY_PADDED_32 = None


def butterfly_padded_forward(x, d_f, twiddle_factors_real, twiddle_factors_imag, M, x_gate=None):
    """
    Butterfly padded forward pass (function API).

    Args:
        x: Input [B, H, M] (real values)
        d_f: Diagonal factors [N, N] (complex64)
        twiddle_factors_real: Real part [H, N, L]
        twiddle_factors_imag: Imag part [H, N, L]
        M: Input sequence length
        x_gate: Optional gating [B, H, M]

    Returns:
        tuple: (out_real, out_imag) each [B, H, N, L]
    """
    global _BUTTERFLY_PADDED_64, _BUTTERFLY_PADDED_32

    N = d_f.shape[0]

    if N == 64:
        if _BUTTERFLY_PADDED_64 is None:
            _BUTTERFLY_PADDED_64 = ButterflyPaddedForward(N=64)
        return _BUTTERFLY_PADDED_64(x, d_f, twiddle_factors_real, twiddle_factors_imag, M, x_gate)
    elif N == 32:
        if _BUTTERFLY_PADDED_32 is None:
            _BUTTERFLY_PADDED_32 = ButterflyPaddedForward(N=32)
        return _BUTTERFLY_PADDED_32(x, d_f, twiddle_factors_real, twiddle_factors_imag, M, x_gate)
    else:
        module = ButterflyPaddedForward(N=N)
        return module(x, d_f, twiddle_factors_real, twiddle_factors_imag, M, x_gate)
