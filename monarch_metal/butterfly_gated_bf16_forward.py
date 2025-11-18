"""
Butterfly FFT forward pass with separate d_f real/imag and required gating - MLX Metal implementation.

Inherits from ButterflyBf16Forward but requires x_gate parameter.
"""

import mlx.core as mx
from .butterfly_bf16_forward import ButterflyBf16Forward


class ButterflyGatedBf16Forward(ButterflyBf16Forward):
    """
    Butterfly FFT forward pass with separate real/imag d_f and required gating.

    Inherits from ButterflyBf16Forward but requires x_gate parameter.
    """
    def __call__(self, x, d_f_real, d_f_imag, twiddles, x_gate):
        """
        Butterfly FFT forward pass with separate d_f real/imag and required gating.

        Args:
            x: Input tensor [B, H, N, L] (real values, float16 or float32)
            d_f_real: Diagonal factors real part [N, N] (float16 or float32)
            d_f_imag: Diagonal factors imag part [N, N] (float16 or float32)
            twiddles: Twiddle factors [H, N, L] (complex64)
            x_gate: Gating tensor [B, H, N, L] - REQUIRED

        Returns:
            out: [B, H, N, L] (complex64)
        """
        # Call parent class with x_gate
        return super().__call__(x, d_f_real, d_f_imag, twiddles, x_gate=x_gate)


# Singleton instances
_BUTTERFLY_GATED_BF16_64 = None
_BUTTERFLY_GATED_BF16_32 = None


def butterfly_gated_bf16_forward(x, d_f_real, d_f_imag, twiddles, x_gate, N=64):
    """
    Butterfly FFT forward pass with separate d_f real/imag and gating.

    Matches monarch_cuda API: butterfly_gated_bf16_forward(x, d_f_real, d_f_imag, twiddle, x_gate)

    Args:
        x: Input tensor [B, H, N, L] (real values, float16 or float32)
        d_f_real: Diagonal factors real part [N, N] (float16 or float32)
        d_f_imag: Diagonal factors imag part [N, N] (float16 or float32)
        twiddles: Twiddle factors [H, N, L] (complex64)
        x_gate: Gating tensor [B, H, N, L] - REQUIRED
        N: Matrix size (32 or 64)

    Returns:
        out: [B, H, N, L] (complex64)
    """
    global _BUTTERFLY_GATED_BF16_64, _BUTTERFLY_GATED_BF16_32

    if N == 64:
        if _BUTTERFLY_GATED_BF16_64 is None:
            _BUTTERFLY_GATED_BF16_64 = ButterflyGatedBf16Forward(N=64)
        return _BUTTERFLY_GATED_BF16_64(x, d_f_real, d_f_imag, twiddles, x_gate)
    elif N == 32:
        if _BUTTERFLY_GATED_BF16_32 is None:
            _BUTTERFLY_GATED_BF16_32 = ButterflyGatedBf16Forward(N=32)
        return _BUTTERFLY_GATED_BF16_32(x, d_f_real, d_f_imag, twiddles, x_gate)
    else:
        module = ButterflyGatedBf16Forward(N=N)
        return module(x, d_f_real, d_f_imag, twiddles, x_gate)
