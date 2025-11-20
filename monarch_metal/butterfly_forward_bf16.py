"""
Butterfly FFT forward pass - MLX Metal implementation with bfloat16 precision.

Uses Metal's bfloat type (brain floating point 16-bit format):
- Real values: bfloat (bfloat16)
- Complex values: complex_bfloat_t (2 x bfloat = 4 bytes)

BFloat16 format: 1 sign bit, 8 exponent bits, 7 mantissa bits
Same exponent range as float32, but reduced precision.

Translates csrc/flashfftconv/butterfly/butterfly_cuda.cu to Metal.
Uses stream chaining to avoid threadgroup memory limits (32KB max).

Phases:
1. Matrix multiply: d_f * x → acc
2. Element-wise complex multiply: acc * twiddles → out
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

# Phase 1: Complex matrix multiply (d_f * x)
_SRC_MATMUL = r"""
// params: [B, H, N, L_band, L_total, l_start]
uint B = params[0];
uint H = params[1];
uint N = params[2];
uint L_band = params[3];
uint L_total = params[4];
uint l_start = params[5];

uint tid = thread_position_in_grid.x;
uint total = B * H * N * L_band;

if (tid >= total) return;

uint l_idx = tid % L_band;
uint global_l = l_idx + l_start;
uint tmp = tid / L_band;
uint row = tmp % N;
uint tmp2 = tmp / N;
uint h = tmp2 % H;
uint b = tmp2 / H;

complex_bfloat_t sum = complex_bfloat_t(0.0bf, 0.0bf);

for (uint k = 0; k < N; k++) {
    uint df_idx = (row * N + k) * 2;
    bfloat d_real = d_f[df_idx];
    bfloat d_imag = d_f[df_idx + 1];

    uint x_idx = (((b * H + h) * N + k) * L_total + global_l);
    bfloat x_val = x[x_idx];

    sum.real += d_real * x_val;
    sum.imag += d_imag * x_val;
}

// Write to acc buffer as [real, imag]
uint out_idx = (((b * H + h) * N + row) * L_total + global_l) * 2;
acc[out_idx] = sum.real;
acc[out_idx + 1] = sum.imag;
"""

# Phase 2: Element-wise complex multiply with twiddles
_SRC_CMUL = r"""
// params: [B, H, N, L_band, L_total, l_start]
uint B = params[0];
uint H = params[1];
uint N = params[2];
uint L_band = params[3];
uint L_total = params[4];
uint l_start = params[5];

uint tid = thread_position_in_grid.x;
uint total = B * H * N * L_band;

if (tid >= total) return;

uint local_l = tid % L_band;
uint global_l = local_l + l_start;
uint tmp = tid / L_band;
uint n_idx = tmp % N;
uint tmp2 = tmp / N;
uint h = tmp2 % H;
uint b = tmp2 / H;

// Read from acc (matmul result) - stored as [real, imag]
uint acc_idx = (((b * H + h) * N + n_idx) * L_total + global_l) * 2;
bfloat a_real = acc[acc_idx];
bfloat a_imag = acc[acc_idx + 1];

// Read twiddle - stored as [H, N, L_total, 2]
uint tw_idx = (h * N * L_total + n_idx * L_total + global_l) * 2;
bfloat t_real = twiddles[tw_idx];
bfloat t_imag = twiddles[tw_idx + 1];

// Complex multiply: (a+bi)(c+di) = (ac-bd) + (ad+bc)i
bfloat real_part = a_real * t_real - a_imag * t_imag;
bfloat imag_part = a_real * t_imag + a_imag * t_real;

// Write as [real, imag]
uint out_idx = tid * 2;
out[out_idx] = real_part;
out[out_idx + 1] = imag_part;
"""


class ButterflyForwardBF16Metal(nn.Module):
    """
    Butterfly FFT forward pass with bfloat16 precision (Metal kernels).

    Compiles Metal kernels once at initialization and reuses them.

    Complex values are represented as [..., 2] arrays where last dimension is [real, imag].
    """
    def __init__(self, N=64, band_size=64, num_streams=4):
        super().__init__()
        self.N = N

        # Compile kernels once - stored as instance variables
        self.kernel_matmul = mx.fast.metal_kernel(
            name="butterfly_matmul_bf16",
            input_names=["params", "d_f", "x"],
            output_names=["acc"],
            header=_HEADER,
            source=_SRC_MATMUL
        )

        self.kernel_cmul = mx.fast.metal_kernel(
            name="butterfly_cmul_bf16",
            input_names=["params", "acc", "twiddles"],
            output_names=["out"],
            header=_HEADER,
            source=_SRC_CMUL
        )

        self.band_size = max(1, band_size)
        self.num_streams = max(1, num_streams)
        self.streams = [mx.new_stream(mx.default_device()) for _ in range(self.num_streams)]

    def _make_band_ranges(self, L):
        if L <= 0:
            return [(0, 0)]
        band = min(self.band_size, L)
        return [(start, min(L, start + band)) for start in range(0, L, band)]

    def __call__(self, x, d_f, twiddles, x_gate=None):
        """
        Butterfly FFT forward pass using stream-chained bfloat16 kernels.

        Args:
            x: Input tensor [B, H, N, L] (real values, bfloat16)
            d_f: Diagonal factors [N, N, 2] (complex as [real, imag], bfloat16)
            twiddles: Twiddle factors [H, N, L, 2] (complex as [real, imag], bfloat16)
            x_gate: Optional gating tensor [B, H, N, L] (real, bfloat16)

        Returns:
            out: [B, H, N, L, 2] (complex as [real, imag], bfloat16)
        """
        # Apply gating if needed
        if x_gate is not None:
            x = mx.multiply(x, x_gate)

        # Use MLX scalars
        B = mx.array(x.shape[0], dtype=mx.uint32)
        H = mx.array(x.shape[1], dtype=mx.uint32)
        N_mx = mx.array(self.N, dtype=mx.uint32)
        L_mx = mx.array(x.shape[3], dtype=mx.uint32)

        one = mx.array(1, dtype=mx.uint32)
        tpg = mx.array(256, dtype=mx.uint32)
        two = mx.array(2, dtype=mx.uint32)

        B_int = int(B.item())
        H_int = int(H.item())
        N_int = int(N_mx.item())
        L_int = x.shape[3]

        flat_x = x.reshape(-1)
        flat_d_f = d_f.reshape(-1)
        flat_twiddles = twiddles.reshape(-1)

        bands = self._make_band_ranges(L_int)
        band_outs = []

        for idx, (start, end) in enumerate(bands):
            if start >= end:
                continue

            band_len = end - start
            stream = self.streams[idx % self.num_streams]

            with mx.stream(stream):
                band_len_mx = mx.array(band_len, dtype=mx.uint32)
                l_start_mx = mx.array(start, dtype=mx.uint32)
                total_band = mx.multiply(mx.multiply(mx.multiply(B, H), N_mx), band_len_mx)
                acc_size = mx.multiply(total_band, two)

                params_mm = mx.stack([B, H, N_mx, band_len_mx, L_mx, l_start_mx])
                grid_mm = (mx.divide(mx.add(total_band, mx.subtract(tpg, one)), tpg), one, one)
                tg_mm = (tpg, one, one)

                acc_band, = self.kernel_matmul(
                    inputs=[params_mm, flat_d_f, flat_x],
                    output_shapes=[(acc_size,)],
                    output_dtypes=[mx.bfloat16],
                    grid=grid_mm,
                    threadgroup=tg_mm
                )

                params_cm = mx.stack([B, H, N_mx, band_len_mx, L_mx, l_start_mx])
                total_cm = total_band
                grid_cm = (mx.divide(mx.add(total_cm, mx.subtract(tpg, one)), tpg), one, one)
                tg_cm = (tpg, one, one)

                out_band, = self.kernel_cmul(
                    inputs=[params_cm, acc_band, flat_twiddles],
                    output_shapes=[(mx.multiply(total_cm, two),)],
                    output_dtypes=[mx.bfloat16],
                    grid=grid_cm,
                    threadgroup=tg_cm
                )

            band_outs.append(out_band.reshape(B_int, H_int, N_int, band_len, 2))

        if not band_outs:
            return mx.zeros((B_int, H_int, N_int, L_int, 2), dtype=mx.bfloat16)

        mx.synchronize()

        out = mx.concatenate(band_outs, axis=3)
        return out


# Singleton instances
_BUTTERFLY_BF16_METAL_64 = None
_BUTTERFLY_BF16_METAL_32 = None


def butterfly_forward_bf16_metal(x, d_f, twiddles, x_gate=None, N=64):
    """
    Butterfly FFT forward pass with bfloat16 precision (function API).

    Uses Metal bfloat type:
    - Real values: bfloat16
    - Complex values: complex_bfloat_t (2 x bfloat16)

    Args:
        x: Input tensor [B, H, N, L] (real values, bfloat16)
        d_f: Diagonal factors [N, N, 2] (complex [real, imag], bfloat16)
        twiddles: Twiddle factors [H, N, L, 2] (complex [real, imag], bfloat16)
        x_gate: Optional gating tensor [B, H, N, L] (real, bfloat16)
        N: Matrix size (32 or 64)

    Returns:
        out: [B, H, N, L, 2] (complex [real, imag], bfloat16)
    """
    global _BUTTERFLY_BF16_METAL_64, _BUTTERFLY_BF16_METAL_32

    if N == 64:
        if _BUTTERFLY_BF16_METAL_64 is None:
            _BUTTERFLY_BF16_METAL_64 = ButterflyForwardBF16Metal(N=64)
        return _BUTTERFLY_BF16_METAL_64(x, d_f, twiddles, x_gate=x_gate)
    elif N == 32:
        if _BUTTERFLY_BF16_METAL_32 is None:
            _BUTTERFLY_BF16_METAL_32 = ButterflyForwardBF16Metal(N=32)
        return _BUTTERFLY_BF16_METAL_32(x, d_f, twiddles, x_gate=x_gate)
    else:
        module = ButterflyForwardBF16Metal(N=N)
        return module(x, d_f, twiddles, x_gate=x_gate)
