"""
Monarch convolution forward - MLX implementation using butterfly Metal kernels.

Composes existing butterfly Metal kernels for FFT-based convolution.

Algorithm:
1. FFT via butterfly_forward (Metal kernels)
2. Element-wise multiply with k_f
3. IFFT via butterfly_ifft_forward (Metal kernels)
"""

import mlx.core as mx
import mlx.nn as nn

from .butterfly_forward import butterfly_forward
from .butterfly_forward import butterfly_ifft_forward


class MonarchConvForward(nn.Module):
    """
    Monarch convolution using butterfly Metal kernels.

    Composes butterfly_forward and butterfly_ifft_forward kernels.
    """
    def __init__(self, sqrt_N=16):
        super().__init__()
        self.sqrt_N = sqrt_N

    def __call__(self, x, k_f, f_sqrt_N_fft, twiddle_factors_fft,
                 f_sqrt_N_ifft, twiddle_factors_ifft,
                 in_gate=None, out_gate=None, fftsize=256, N=256):
        """
        Args:
            x: [B, H, N] real input
            k_f: [H, N] complex filter (complex64)
            f_sqrt_N_fft: [sqrt_N, sqrt_N] complex FFT matrix
            twiddle_factors_fft: [sqrt_N, sqrt_N] complex twiddles
            f_sqrt_N_ifft: [sqrt_N, sqrt_N] complex IFFT matrix
            twiddle_factors_ifft: [sqrt_N, sqrt_N] complex twiddles
            in_gate: [B, H, N] optional input gating
            out_gate: [B, H, N] optional output gating

        Returns:
            [B, H, N] real output
        """
        B, H, L = x.shape

        # Reshape for butterfly: [B, H, sqrt_N, sqrt_N]
        x_reshaped = x.reshape(B, H, self.sqrt_N, self.sqrt_N)

        # Reshape gates if provided
        in_gate_reshaped = None
        if in_gate is not None:
            in_gate_reshaped = in_gate.reshape(B, H, self.sqrt_N, self.sqrt_N)

        out_gate_reshaped = None
        if out_gate is not None:
            out_gate_reshaped = out_gate.reshape(B, H, self.sqrt_N, self.sqrt_N)

        # Expand twiddles to [H, sqrt_N, sqrt_N]
        twiddles_fft = mx.broadcast_to(mx.expand_dims(twiddle_factors_fft, 0), (H, self.sqrt_N, self.sqrt_N))
        twiddles_ifft = mx.broadcast_to(mx.expand_dims(twiddle_factors_ifft, 0), (H, self.sqrt_N, self.sqrt_N))

        # 1. FFT via butterfly_forward
        x_freq = butterfly_forward(x_reshaped, f_sqrt_N_fft, twiddles_fft, in_gate_reshaped, N=self.sqrt_N)

        # 2. Frequency domain filter
        k_f_reshaped = k_f.reshape(1, H, self.sqrt_N, self.sqrt_N)
        x_filtered = mx.multiply(x_freq, k_f_reshaped)

        # 3. IFFT via butterfly_ifft
        # Split into real/imag for ifft kernel
        x_filt_real = mx.real(x_filtered)
        x_filt_imag = mx.imag(x_filtered)

        # Split twiddles
        twiddles_ifft_real = mx.real(twiddles_ifft)
        twiddles_ifft_imag = mx.imag(twiddles_ifft)

        # IFFT returns real only
        out = butterfly_ifft_forward(
            x_filt_real, x_filt_imag,
            f_sqrt_N_ifft,
            twiddles_ifft_real, twiddles_ifft_imag,
            out_gate=out_gate_reshaped
        )

        # Reshape back
        out = out.reshape(B, H, N)

        return out


def monarch_conv_forward(x, k_f, f_sqrt_N_fft, twiddle_factors_fft,
                         f_sqrt_N_ifft, twiddle_factors_ifft,
                         in_gate=None, out_gate=None,
                         fftsize=256, N=256, sqrt_N=16):
    """Function API for monarch convolution."""
    module = MonarchConvForward(sqrt_N=sqrt_N)
    return module(x, k_f, f_sqrt_N_fft, twiddle_factors_fft,
                  f_sqrt_N_ifft, twiddle_factors_ifft,
                  in_gate, out_gate, fftsize, N)
