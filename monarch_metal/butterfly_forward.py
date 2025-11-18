"""
Butterfly FFT forward pass - MLX Metal implementation.

Translates csrc/flashfftconv/butterfly/butterfly_cuda.cu to Metal.
Uses stream chaining to avoid threadgroup memory limits (32KB max).

Phases:
1. Matrix multiply: d_f * x → acc
2. Element-wise complex multiply: acc * twiddles → out
"""

import mlx.core as mx
import mlx.nn as nn

# Metal kernel header
_HEADER = """#include <metal_stdlib>
using namespace metal;
"""

# Phase 1: Complex matrix multiply (d_f * x)
_SRC_MATMUL = r"""
// params: [B, H, N, L, t_step]
uint B = params[0];
uint H = params[1];
uint N = params[2];
uint L = params[3];
uint t_step = params[4];

uint tid = thread_position_in_grid.x;
uint batch_offset = tid / (N * N);
uint local_idx = tid % (N * N);
uint row = local_idx / N;
uint col = local_idx % N;

if (batch_offset >= B * H) return;

uint b = batch_offset / H;
uint h = batch_offset % H;

// Input offset for this time step
uint x_offset = (b * H * N * L) + (h * N * L) + (t_step * N) + col;

// Accumulate: sum_k(d_f[row,k] * x[k,col])
complex64_t sum = complex64_t(0.0f, 0.0f);

for (uint k = 0; k < N; k++) {
    complex64_t d_val = d_f[row * N + k];
    float x_val = x[x_offset + k * L];

    sum.real += d_val.real * x_val;
    sum.imag += d_val.imag * x_val;
}

// Write to acc buffer
uint out_idx = batch_offset * N * N + row * N + col;
acc[out_idx] = sum;
"""

# Phase 2: Element-wise complex multiply with twiddles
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

// Read from acc (matmul result)
uint acc_idx = (b * H + h) * N * N + n_idx * N + (l_idx % N);
complex64_t a = acc[acc_idx];

// Read twiddle
uint tw_idx = h * N * L + n_idx * L + l_idx;
complex64_t t = twiddles[tw_idx];

// Complex multiply
float real_part = a.real * t.real - a.imag * t.imag;
float imag_part = a.real * t.imag + a.imag * t.real;

out[tid] = complex64_t(real_part, imag_part);
"""


class ButterflyForward(nn.Module):
    """
    Butterfly FFT forward pass as nn.Module.

    Compiles Metal kernels once at initialization and reuses them.
    """
    def __init__(self, N=64):
        super().__init__()
        self.N = N

        # Compile kernels once - stored as instance variables
        self.kernel_matmul = mx.fast.metal_kernel(
            name="butterfly_matmul",
            input_names=["params", "d_f", "x"],
            output_names=["acc"],
            header=_HEADER,
            source=_SRC_MATMUL
        )

        self.kernel_cmul = mx.fast.metal_kernel(
            name="butterfly_cmul",
            input_names=["params", "acc", "twiddles"],
            output_names=["out"],
            header=_HEADER,
            source=_SRC_CMUL
        )

    def __call__(self, x, d_f, twiddles, x_gate=None):
        """
        Butterfly FFT forward pass using stream-chained kernels.

        Args:
            x: Input tensor [B, H, N, L] (real values, float32)
            d_f: Diagonal factors [N, N] (complex64)
            twiddles: Twiddle factors [H, N, L] (complex64)
            x_gate: Optional gating tensor [B, H, N, L] (real, float32)

        Returns:
            out: [B, H, N, L] (complex64)
        """
        # Apply gating if needed
        if x_gate is not None:
            x = mx.multiply(x, x_gate)

        # Use MLX scalars
        B = mx.array(x.shape[0], dtype=mx.uint32)
        H = mx.array(x.shape[1], dtype=mx.uint32)
        N_mx = mx.array(self.N, dtype=mx.uint32)
        L = mx.array(x.shape[3], dtype=mx.uint32)

        one = mx.array(1, dtype=mx.uint32)
        tpg = mx.array(256, dtype=mx.uint32)

        # Allocate intermediate buffer for matmul result
        acc_size = mx.multiply(mx.multiply(mx.multiply(B, H), N_mx), N_mx)

        # Process as single time step (simplified from CUDA's 16-step loop)
        # Phase 1: Matrix multiply d_f * x
        params_mm = mx.stack([B, H, N_mx, L, mx.array(0, dtype=mx.uint32)])

        total_mm = mx.multiply(mx.multiply(B, H), mx.multiply(N_mx, N_mx))
        grid_mm = (mx.divide(mx.add(total_mm, mx.subtract(tpg, one)), tpg), one, one)
        tg_mm = (tpg, one, one)

        acc, = self.kernel_matmul(
            inputs=[params_mm, d_f.reshape(-1), x.reshape(-1)],
            output_shapes=[(acc_size,)],
            output_dtypes=[mx.complex64],
            grid=grid_mm,
            threadgroup=tg_mm
        )

        # Phase 2: Element-wise complex multiply with twiddles
        params_cm = mx.stack([B, H, N_mx, L])

        out_size = mx.multiply(mx.multiply(mx.multiply(B, H), N_mx), L)
        total_cm = out_size
        grid_cm = (mx.divide(mx.add(total_cm, mx.subtract(tpg, one)), tpg), one, one)
        tg_cm = (tpg, one, one)

        out, = self.kernel_cmul(
            inputs=[params_cm, acc, twiddles.reshape(-1)],
            output_shapes=[(out_size,)],
            output_dtypes=[mx.complex64],
            grid=grid_cm,
            threadgroup=tg_cm
        )

        # Reshape needs Python ints
        B_int = int(B.item())
        H_int = int(H.item())
        N_int = int(N_mx.item())
        L_int = int(L.item())

        out = out.reshape(B_int, H_int, N_int, L_int)

        return out


# Singleton instances
_BUTTERFLY_64 = None
_BUTTERFLY_32 = None


def butterfly_forward(x, d_f, twiddles, x_gate=None, N=64):
    """
    Butterfly FFT forward pass (function API for backward compatibility).

    Matches monarch_cuda API: butterfly_forward(x, d_f, twiddle, x_gate, N)

    Args:
        x: Input tensor [B, H, N, L] (real values, float32)
        d_f: Diagonal factors [N, N] (complex64)
        twiddles: Twiddle factors [H, N, L] (complex64)
        x_gate: Optional gating tensor [B, H, N, L] (real, float32)
        N: Matrix size (32 or 64)

    Returns:
        out: [B, H, N, L] (complex64)
    """
    global _BUTTERFLY_64, _BUTTERFLY_32

    if N == 64:
        if _BUTTERFLY_64 is None:
            _BUTTERFLY_64 = ButterflyForward(N=64)
        return _BUTTERFLY_64(x, d_f, twiddles, x_gate=x_gate)
    elif N == 32:
        if _BUTTERFLY_32 is None:
            _BUTTERFLY_32 = ButterflyForward(N=32)
        return _BUTTERFLY_32(x, d_f, twiddles, x_gate=x_gate)
    else:
        module = ButterflyForward(N=N)
        return module(x, d_f, twiddles, x_gate=x_gate)


# =============================================================================
# Butterfly IFFT Variants (Metal kernel implementations)
# =============================================================================

# Phase 1: Complex multiply x * twiddles
_SRC_IFFT_CMUL = r"""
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

// Read x real/imag
float xr = x_real[tid];
float xi = x_imag[tid];

// Read twiddle real/imag
uint tw_idx = h * N * L + n_idx * L + l_idx;
float tr = tw_real[tw_idx];
float ti = tw_imag[tw_idx];

// Complex multiply: (a+bi)(c+di) = (ac-bd) + (ad+bc)i
float real_part = xr * tr - xi * ti;
float imag_part = xr * ti + xi * tr;

acc_real[tid] = real_part;
acc_imag[tid] = imag_part;
"""

# Phase 2: Matrix multiply d_f @ acc, extract real part
_SRC_IFFT_MATMUL = r"""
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
float sum = 0.0f;

for (uint k = 0; k < N; k++) {
    // d_f is complex [N, N]
    uint df_idx = row * N + k;
    float dfr = d_f_real[df_idx];
    float dfi = d_f_imag[df_idx];

    // acc is complex [B, H, N, L]
    uint acc_idx = (b * H + h) * N * L + k * L + col;
    float accr = acc_real[acc_idx];
    float acci = acc_imag[acc_idx];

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


class ButterflyIfftForward(nn.Module):
    """
    Butterfly inverse FFT forward pass (Metal kernels).

    Returns real part only of: d_f @ (x * twiddles)
    """
    def __init__(self, N=64):
        super().__init__()
        self.N = N

        # Compile kernels once
        self.kernel_cmul = mx.fast.metal_kernel(
            name="butterfly_ifft_cmul",
            input_names=["params", "x_real", "x_imag", "tw_real", "tw_imag"],
            output_names=["acc_real", "acc_imag"],
            header=_HEADER,
            source=_SRC_IFFT_CMUL
        )

        self.kernel_matmul = mx.fast.metal_kernel(
            name="butterfly_ifft_matmul",
            input_names=["params", "d_f_real", "d_f_imag", "acc_real", "acc_imag", "out_gate"],
            output_names=["out"],
            header=_HEADER,
            source=_SRC_IFFT_MATMUL
        )

    def __call__(self, x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, out_gate=None):
        """
        Args:
            x_real: Real part [B, H, N, L] (float32)
            x_imag: Imag part [B, H, N, L] (float32)
            d_f: Diagonal factors [N, N] (complex64)
            twiddle_factors_real: Real part [H, N, L] (float32)
            twiddle_factors_imag: Imag part [H, N, L] (float32)
            out_gate: Optional gating [B, H, N, L] (float32)

        Returns:
            out: Real part only [B, H, N, L] (float32)
        """
        # Split d_f into real/imag
        d_f_real = mx.real(d_f)
        d_f_imag = mx.imag(d_f)

        B = mx.array(x_real.shape[0], dtype=mx.uint32)
        H = mx.array(x_real.shape[1], dtype=mx.uint32)
        N_mx = mx.array(self.N, dtype=mx.uint32)
        L = mx.array(x_real.shape[3], dtype=mx.uint32)

        one = mx.array(1, dtype=mx.uint32)
        tpg = mx.array(256, dtype=mx.uint32)

        # Phase 1: Complex multiply x * twiddles
        params_cm = mx.stack([B, H, N_mx, L])
        total_cm = mx.multiply(mx.multiply(mx.multiply(B, H), N_mx), L)
        grid_cm = (mx.divide(mx.add(total_cm, mx.subtract(tpg, one)), tpg), one, one)
        tg_cm = (tpg, one, one)

        acc_real, acc_imag = self.kernel_cmul(
            inputs=[params_cm, x_real.reshape(-1), x_imag.reshape(-1),
                   twiddle_factors_real.reshape(-1), twiddle_factors_imag.reshape(-1)],
            output_shapes=[(total_cm,), (total_cm,)],
            output_dtypes=[mx.float32, mx.float32],
            grid=grid_cm,
            threadgroup=tg_cm
        )

        # Phase 2: Matrix multiply d_f @ acc (per timestep)
        has_gate = mx.array(1 if out_gate is not None else 0, dtype=mx.uint32)

        # Create dummy out_gate if None
        if out_gate is None:
            out_gate_data = mx.ones((1,), dtype=mx.float32)
        else:
            out_gate_data = out_gate.reshape(-1)

        params_mm = mx.stack([B, H, N_mx, L, mx.array(0, dtype=mx.uint32), has_gate])
        total_mm = mx.multiply(mx.multiply(B, H), mx.multiply(N_mx, N_mx))
        grid_mm = (mx.divide(mx.add(total_mm, mx.subtract(tpg, one)), tpg), one, one)
        tg_mm = (tpg, one, one)

        out_size = total_cm

        out, = self.kernel_matmul(
            inputs=[params_mm, d_f_real.reshape(-1), d_f_imag.reshape(-1),
                   acc_real, acc_imag, out_gate_data],
            output_shapes=[(out_size,)],
            output_dtypes=[mx.float32],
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
_BUTTERFLY_IFFT_64 = None
_BUTTERFLY_IFFT_32 = None


def butterfly_ifft_forward(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, out_gate=None):
    """
    Butterfly inverse FFT forward pass (Metal kernels).

    Computation: real( d_f @ (x * twiddles) )

    Args:
        x_real: Real part of input [B, H, N, L] (float32)
        x_imag: Imag part of input [B, H, N, L] (float32)
        d_f: Diagonal factors [N, N] (complex64)
        twiddle_factors_real: Twiddle factors real part [H, N, L] (float32)
        twiddle_factors_imag: Twiddle factors imag part [H, N, L] (float32)
        out_gate: Optional gating tensor [B, H, N, L] (float32)

    Returns:
        out: Real part only [B, H, N, L] (float32)
    """
    global _BUTTERFLY_IFFT_64, _BUTTERFLY_IFFT_32

    N = x_real.shape[2]

    if N == 64:
        if _BUTTERFLY_IFFT_64 is None:
            _BUTTERFLY_IFFT_64 = ButterflyIfftForward(N=64)
        return _BUTTERFLY_IFFT_64(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, out_gate=out_gate)
    elif N == 32:
        if _BUTTERFLY_IFFT_32 is None:
            _BUTTERFLY_IFFT_32 = ButterflyIfftForward(N=32)
        return _BUTTERFLY_IFFT_32(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, out_gate=out_gate)
    else:
        module = ButterflyIfftForward(N=N)
        return module(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, out_gate=out_gate)


def butterfly_ifft_gated_forward(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, out_gate):
    """
    Butterfly inverse FFT forward pass with gating (out_gate required).

    Args:
        x_real: Real part of input [B, H, N, L] (float16 or float32)
        x_imag: Imag part of input [B, H, N, L] (float16 or float32)
        d_f: Diagonal factors [N, N] (complex64)
        twiddle_factors_real: Twiddle factors real part [H, N, L] (float16 or float32)
        twiddle_factors_imag: Twiddle factors imag part [H, N, L] (float16 or float32)
        out_gate: Gating tensor [B, H, N, L] - REQUIRED

    Returns:
        out: Real part only [B, H, N, L] (float16 or float32)
    """
    return butterfly_ifft_forward(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, out_gate=out_gate)


def butterfly_ifft_bf16_forward(x_real, x_imag, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, out_gate=None):
    """
    Butterfly inverse FFT forward pass with separate d_f real/imag.

    Args:
        x_real: Real part of input [B, H, N, L] (float16 or float32)
        x_imag: Imag part of input [B, H, N, L] (float16 or float32)
        d_f_real: Diagonal factors real part [N, N] (float16 or float32)
        d_f_imag: Diagonal factors imag part [N, N] (float16 or float32)
        twiddle_factors_real: Twiddle factors real part [H, N, L] (float16 or float32)
        twiddle_factors_imag: Twiddle factors imag part [H, N, L] (float16 or float32)
        out_gate: Optional gating tensor [B, H, N, L] (float16 or float32)

    Returns:
        out: Real part only [B, H, N, L] (float16 or float32)
    """
    # Combine d_f real/imag into complex
    d_f = mx.array(d_f_real, dtype=mx.float32) + 1j * mx.array(d_f_imag, dtype=mx.float32)
    d_f = d_f.astype(mx.complex64)

    return butterfly_ifft_forward(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, out_gate=out_gate)


def butterfly_ifft_gated_bf16_forward(x_real, x_imag, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, out_gate):
    """
    Butterfly inverse FFT forward pass with separate d_f real/imag and gating.

    Args:
        x_real: Real part of input [B, H, N, L] (float16 or float32)
        x_imag: Imag part of input [B, H, N, L] (float16 or float32)
        d_f_real: Diagonal factors real part [N, N] (float16 or float32)
        d_f_imag: Diagonal factors imag part [N, N] (float16 or float32)
        twiddle_factors_real: Twiddle factors real part [H, N, L] (float16 or float32)
        twiddle_factors_imag: Twiddle factors imag part [H, N, L] (float16 or float32)
        out_gate: Gating tensor [B, H, N, L] - REQUIRED

    Returns:
        out: Real part only [B, H, N, L] (float16 or float32)
    """
    return butterfly_ifft_bf16_forward(x_real, x_imag, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, out_gate=out_gate)
