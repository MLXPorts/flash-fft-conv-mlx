"""
Butterfly FFT forward pass with separate d_f real/imag arrays (bf16/fp16 variant) - MLX Metal implementation.

Inherits from ButterflyForward.
Accepts d_f as separate real/imag arrays instead of complex64.
"""

import mlx.core as mx
from .butterfly_forward import ButterflyForward


class ButterflyBf16Forward(ButterflyForward):
    """
    Butterfly FFT forward pass with separate real/imag d_f arrays (bf16/fp16 variant).

    Inherits kernel compilation from ButterflyForward.
    Accepts d_f as separate real/imag arrays instead of complex64.
    """
    def __call__(self, x, d_f_real, d_f_imag, twiddles, x_gate=None):
        """
        Butterfly FFT forward pass with separate d_f real/imag.

        Args:
            x: Input tensor [B, H, N, L] (real values, float16 or float32)
            d_f_real: Diagonal factors real part [N, N] (float16 or float32)
            d_f_imag: Diagonal factors imag part [N, N] (float16 or float32)
            twiddles: Twiddle factors [H, N, L] (complex64)
            x_gate: Optional gating tensor [B, H, N, L]

        Returns:
            out: [B, H, N, L] (complex64)
        """
        # Combine real/imag into complex64
        # MLX doesn't have bfloat16, so we use float16 or float32
        d_f = mx.array(d_f_real, dtype=mx.float32) + 1j * mx.array(d_f_imag, dtype=mx.float32)
        d_f = d_f.astype(mx.complex64)

        # Call parent class
        return super().__call__(x, d_f, twiddles, x_gate=x_gate)


# Singleton instances
_BUTTERFLY_BF16_64 = None
_BUTTERFLY_BF16_32 = None


def butterfly_bf16_forward(x, d_f_real, d_f_imag, twiddles, N=64):
    """
    Butterfly FFT forward pass with separate d_f real/imag (bf16/fp16 variant).

    Matches monarch_cuda API: butterfly_bf16_forward(x, d_f_real, d_f_imag, twiddle)

    Args:
        x: Input tensor [B, H, N, L] (real values, float16 or float32)
        d_f_real: Diagonal factors real part [N, N] (float16 or float32)
        d_f_imag: Diagonal factors imag part [N, N] (float16 or float32)
        twiddles: Twiddle factors [H, N, L] (complex64)
        N: Matrix size (32 or 64)

    Returns:
        out: [B, H, N, L] (complex64)
    """
    global _BUTTERFLY_BF16_64, _BUTTERFLY_BF16_32

    if N == 64:
        if _BUTTERFLY_BF16_64 is None:
            _BUTTERFLY_BF16_64 = ButterflyBf16Forward(N=64)
        return _BUTTERFLY_BF16_64(x, d_f_real, d_f_imag, twiddles)
    elif N == 32:
        if _BUTTERFLY_BF16_32 is None:
            _BUTTERFLY_BF16_32 = ButterflyBf16Forward(N=32)
        return _BUTTERFLY_BF16_32(x, d_f_real, d_f_imag, twiddles)
    else:
        module = ButterflyBf16Forward(N=N)
        return module(x, d_f_real, d_f_imag, twiddles)
