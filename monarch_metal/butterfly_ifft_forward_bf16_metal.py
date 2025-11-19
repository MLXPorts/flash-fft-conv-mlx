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

// Read x real/imag - stored as [B, H, N, L_total, 2]
uint x_idx = (((b * H + h) * N + n_idx) * L_total + global_l) * 2;
bfloat xr = x[x_idx];
bfloat xi = x[x_idx + 1];

// Read twiddle real/imag - stored as [H, N, L_total, 2]
uint tw_idx = (h * N * L_total + n_idx * L_total + global_l) * 2;
bfloat tr = twiddles[tw_idx];
bfloat ti = twiddles[tw_idx + 1];

// Complex multiply: (a+bi)(c+di) = (ac-bd) + (ad+bc)i
bfloat real_part = xr * tr - xi * ti;
bfloat imag_part = xr * ti + xi * tr;

// Write to acc - stored as [B, H, N, L_band, 2]
uint acc_idx = tid * 2;
acc[acc_idx] = real_part;
acc[acc_idx + 1] = imag_part;
"""

# Phase 2: Matrix multiply d_f @ acc, extract real part
_SRC_MATMUL_REAL = r"""
// params: [B, H, N, L_band, L_total, l_start, has_gate]
uint B = params[0];
uint H = params[1];
uint N = params[2];
uint L_band = params[3];
uint L_total = params[4];
uint l_start = params[5];
uint has_gate = params[6];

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

bfloat sum = 0.0bf;

for (uint k = 0; k < N; k++) {
    uint df_idx = (n_idx * N + k) * 2;
    bfloat dfr = d_f[df_idx];
    bfloat dfi = d_f[df_idx + 1];

    uint acc_idx = (((b * H + h) * N + k) * L_total + global_l) * 2;
    bfloat accr = acc[acc_idx];
    bfloat acci = acc[acc_idx + 1];

    sum += dfr * accr - dfi * acci;
}

uint gate_idx = (((b * H + h) * N) + n_idx) * L_total + global_l;

if (has_gate) {
    sum *= out_gate[gate_idx];
}

uint out_idx = tid;
out[out_idx] = sum;
"""


class ButterflyIfftForwardBF16Metal(nn.Module):
    """
    Butterfly IFFT forward pass with bfloat16 precision (Metal kernels).

    Compiles Metal kernels once at initialization and reuses them.

    Complex values are represented as [..., 2] arrays where last dimension is [real, imag].
    Returns real part only.
    """
    def __init__(self, N=64, band_size=64, num_streams=4):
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

        self.band_size = max(1, band_size)
        self.num_streams = max(1, num_streams)
        self.streams = [mx.new_stream(mx.default_device()) for _ in range(self.num_streams)]

    def _make_band_ranges(self, L):
        if L <= 0:
            return [(0, 0)]
        band = min(self.band_size, L)
        return [(start, min(L, start + band)) for start in range(0, L, band)]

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
        L_mx = mx.array(x.shape[3], dtype=mx.uint32)

        one = mx.array(1, dtype=mx.uint32)
        tpg = mx.array(256, dtype=mx.uint32)
        two = mx.array(2, dtype=mx.uint32)

        B_int = int(B.item())
        H_int = int(H.item())
        N_int = int(N_mx.item())
        L_int = x.shape[3]

        has_gate = mx.array(1 if out_gate is not None else 0, dtype=mx.uint32)
        if out_gate is None:
            out_gate_data = mx.ones((1,), dtype=mx.bfloat16)
        else:
            out_gate_data = out_gate.reshape(-1)

        flat_x = x.reshape(-1)
        flat_twiddles = twiddles.reshape(-1)
        flat_d_f = d_f.reshape(-1)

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

                params_cm = mx.stack([B, H, N_mx, band_len_mx, L_mx, l_start_mx])
                grid_cm = (mx.divide(mx.add(total_band, mx.subtract(tpg, one)), tpg), one, one)
                tg_cm = (tpg, one, one)

                acc_band, = self.kernel_cmul(
                    inputs=[params_cm, flat_x, flat_twiddles],
                    output_shapes=[(acc_size,)],
                    output_dtypes=[mx.bfloat16],
                    grid=grid_cm,
                    threadgroup=tg_cm
                )

                params_mm = mx.stack([B, H, N_mx, band_len_mx, L_mx, l_start_mx, has_gate])
                total_mm = total_band
                grid_mm = (mx.divide(mx.add(total_mm, mx.subtract(tpg, one)), tpg), one, one)
                tg_mm = (tpg, one, one)

                out_band, = self.kernel_matmul(
                    inputs=[params_mm, flat_d_f, acc_band, out_gate_data],
                    output_shapes=[(total_mm,)],
                    output_dtypes=[mx.bfloat16],
                    grid=grid_mm,
                    threadgroup=tg_mm
                )

            band_outs.append(out_band.reshape(B_int, H_int, N_int, band_len))

        if not band_outs:
            return mx.zeros((B_int, H_int, N_int, L_int), dtype=mx.bfloat16)

        mx.synchronize()

        out = mx.concatenate(band_outs, axis=3)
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
