"""
Butterfly padded forward pass - MLX Metal implementation with bbfloat16 precision.

This version matches CUDA precision exactly:
- Real values: bfloat (bbfloat16)
- Complex values: complex_bfloat_t (2 x bfloat16 = 4 bytes)

Translates csrc/flashfftconv/butterfly/butterfly_padded_cuda.cu to Metal.
Uses stream chaining per timestep.

CUDA algorithm (per timestep):
1. Load x with padding check (idx < M/2)
2. Apply optional gating
3. Complex matmul: d_f @ x → acc
4. Element-wise complex multiply: acc * twiddles → out

Metal phases per timestep:
1. Load and gate x with padding → x_gated
2. Matrix multiply: d_f @ x_gated → acc
3. Complex multiply: acc * twiddles → out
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

bfloat val = 0.0bf;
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
bfloat acc_real = 0.0bf;
bfloat acc_imag = 0.0bf;

for (uint k = 0; k < N; k++) {
    // d_f is stored as [N, N, 2] with [real, imag]
    uint d_f_idx = (row * N + k) * 2;
    bfloat df_r = d_f[d_f_idx];
    bfloat df_i = d_f[d_f_idx + 1];

    uint x_idx = b * H * N + h * N + k;
    bfloat x_val = x_gated[x_idx];

    acc_real += df_r * x_val;
    acc_imag += df_i * x_val;
}

// Write as [real, imag]
uint out_idx = tid * 2;
acc_out[out_idx] = acc_real;
acc_out[out_idx + 1] = acc_imag;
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

// Read accumulator - stored as [B, H, N, 2]
uint acc_idx = tid * 2;
bfloat acc_r = acc[acc_idx];
bfloat acc_i = acc[acc_idx + 1];

// Read twiddle - stored as [H, N, L, 2]
uint tw_idx = (h * N * L + n * L + t_step) * 2;
bfloat tw_r = twiddles[tw_idx];
bfloat tw_i = twiddles[tw_idx + 1];

// Complex multiply: (acc_r + j*acc_i) * (tw_r + j*tw_i)
bfloat out_r = acc_r * tw_r - acc_i * tw_i;
bfloat out_i = acc_r * tw_i + acc_i * tw_r;

// Write to output at correct position - stored as [B, H, N, L, 2]
uint out_idx = (b * H * N * L + h * N * L + n * L + t_step) * 2;
out[out_idx] = out_r;
out[out_idx + 1] = out_i;
"""


class ButterflyPaddedForwardBF16Metal(nn.Module):
    """
    Butterfly padded forward pass with bbfloat16 precision (matching CUDA).

    Handles variable-length sequences with padding.
    Complex values are represented as [..., 2] arrays where last dimension is [real, imag].
    """
    def __init__(self, N=64):
        super().__init__()
        self.N = N

        # Compile Metal kernels once
        self.kernel_load = mx.fast.metal_kernel(
            name="butterfly_padded_load_bf16_metal",
            input_names=["params", "x", "x_gate"],
            output_names=["x_gated"],
            header=_HEADER,
            source=_SRC_LOAD_GATED
        )

        self.kernel_matmul = mx.fast.metal_kernel(
            name="butterfly_padded_matmul_bf16_metal",
            input_names=["params", "d_f", "x_gated"],
            output_names=["acc_out"],
            header=_HEADER,
            source=_SRC_MATMUL
        )

        self.kernel_cmul = mx.fast.metal_kernel(
            name="butterfly_padded_cmul_bf16_metal",
            input_names=["params", "acc", "twiddles"],
            output_names=["out"],
            header=_HEADER,
            source=_SRC_CMUL
        )

    def __call__(self, x, d_f, twiddles, M, x_gate=None):
        """
        Butterfly padded forward pass using stream-chained bfloat16 kernels.

        Args:
            x: Input [B, H, M] (real values, padded input sequence, bfloat16)
            d_f: Diagonal factors [N, N, 2] (complex as [real, imag], bfloat16)
            twiddles: Twiddle factors [H, N, L, 2] (complex as [real, imag], bfloat16)
            M: Input sequence length (with padding)
            x_gate: Optional gating [B, H, M] (real, bfloat16)

        Returns:
            out: [B, H, N, L, 2] (complex as [real, imag], bfloat16)
        """
        B, H, M_input = x.shape
        _, N, L, _ = twiddles.shape  # Last dim is 2 for [real, imag]

        # MLX scalars
        B_mx = mx.array(B, dtype=mx.uint32)
        H_mx = mx.array(H, dtype=mx.uint32)
        N_mx = mx.array(self.N, dtype=mx.uint32)
        L_mx = mx.array(L, dtype=mx.uint32)
        M_mx = mx.array(M, dtype=mx.uint32)

        one = mx.array(1, dtype=mx.uint32)
        tpg = mx.array(256, dtype=mx.uint32)

        # Allocate final output
        out_size_total = mx.multiply(mx.multiply(mx.multiply(mx.multiply(B_mx, H_mx), N_mx), L_mx), mx.array(2, dtype=mx.uint32))
        out_final = mx.zeros((out_size_total,), dtype=mx.bfloat16)

        # Process each timestep
        for t in range(L):
            t_step = mx.array(t, dtype=mx.uint32)

            # Phase 1: Load and gate
            has_gate = mx.array(1 if x_gate is not None else 0, dtype=mx.uint32)
            params_load = mx.stack([B_mx, H_mx, N_mx, M_mx, t_step, has_gate])

            gate_input = x_gate.reshape(-1) if x_gate is not None else mx.zeros((1,), dtype=mx.bfloat16)

            load_size = mx.multiply(mx.multiply(B_mx, H_mx), N_mx)
            total_load = load_size
            grid_load = (mx.divide(mx.add(total_load, mx.subtract(tpg, one)), tpg), one, one)
            tg_load = (tpg, one, one)

            x_gated, = self.kernel_load(
                inputs=[params_load, x.reshape(-1), gate_input],
                output_shapes=[(load_size,)],
                output_dtypes=[mx.bfloat16],
                grid=grid_load,
                threadgroup=tg_load
            )

            # Phase 2: Matrix multiply
            params_mm = mx.stack([B_mx, H_mx, N_mx])

            acc_size = mx.multiply(load_size, mx.array(2, dtype=mx.uint32))  # complex = 2 values
            total_mm = load_size
            grid_mm = (mx.divide(mx.add(total_mm, mx.subtract(tpg, one)), tpg), one, one)
            tg_mm = (tpg, one, one)

            acc, = self.kernel_matmul(
                inputs=[params_mm, d_f.reshape(-1), x_gated],
                output_shapes=[(acc_size,)],
                output_dtypes=[mx.bfloat16],
                grid=grid_mm,
                threadgroup=tg_mm
            )

            # Phase 3: Complex multiply with twiddles
            params_cm = mx.stack([B_mx, H_mx, N_mx, L_mx, t_step])

            total_cm = load_size
            grid_cm = (mx.divide(mx.add(total_cm, mx.subtract(tpg, one)), tpg), one, one)
            tg_cm = (tpg, one, one)

            out_step, = self.kernel_cmul(
                inputs=[params_cm, acc, twiddles.reshape(-1)],
                output_shapes=[(out_size_total,)],
                output_dtypes=[mx.bfloat16],
                grid=grid_cm,
                threadgroup=tg_cm
            )

            # Accumulate
            out_final = mx.add(out_final, out_step)

        # Reshape output
        B_int = int(B_mx.item())
        H_int = int(H_mx.item())
        N_int = int(N_mx.item())
        L_int = int(L_mx.item())

        out_final = out_final.reshape(B_int, H_int, N_int, L_int, 2)

        return out_final


# Singleton instances
_BUTTERFLY_PADDED_BF16Metal_64 = None
_BUTTERFLY_PADDED_BF16Metal_32 = None


def butterfly_padded_forward_bf16_metal(x, d_f, twiddles, M, x_gate=None, N=64):
    """
    Butterfly padded forward pass with bbfloat16 precision (function API).

    Matches CUDA precision exactly:
    - Real values: bfloat16
    - Complex values: complex_bfloat_t (2 x bfloat16)

    Args:
        x: Input [B, H, M] (real values, bfloat16)
        d_f: Diagonal factors [N, N, 2] (complex [real, imag], bfloat16)
        twiddles: Twiddle factors [H, N, L, 2] (complex [real, imag], bfloat16)
        M: Input sequence length
        x_gate: Optional gating [B, H, M] (real, bfloat16)
        N: Matrix size (32 or 64)

    Returns:
        out: [B, H, N, L, 2] (complex [real, imag], bfloat16)
    """
    global _BUTTERFLY_PADDED_BF16Metal_64, _BUTTERFLY_PADDED_BF16Metal_32

    if N == 64:
        if _BUTTERFLY_PADDED_BF16Metal_64 is None:
            _BUTTERFLY_PADDED_BF16Metal_64 = ButterflyPaddedForwardBF16Metal(N=64)
        return _BUTTERFLY_PADDED_BF16Metal_64(x, d_f, twiddles, M, x_gate)
    elif N == 32:
        if _BUTTERFLY_PADDED_BF16Metal_32 is None:
            _BUTTERFLY_PADDED_BF16Metal_32 = ButterflyPaddedForwardBF16Metal(N=32)
        return _BUTTERFLY_PADDED_BF16Metal_32(x, d_f, twiddles, M, x_gate)
    else:
        module = ButterflyPaddedForwardBF16Metal(N=N)
        return module(x, d_f, twiddles, M, x_gate)
