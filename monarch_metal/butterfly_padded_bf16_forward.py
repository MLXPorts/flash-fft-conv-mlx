"""
Butterfly padded forward with separate d_f real/imag (bf16/fp16 variant) - MLX Metal implementation.

Inherits from ButterflyPaddedForward.
"""

import mlx.core as mx
from .butterfly_padded import ButterflyPaddedForward


class ButterflyPaddedBf16Forward(ButterflyPaddedForward):
    """
    Butterfly padded forward with separate d_f real/imag (bf16/fp16 variant).
    Inherits from ButterflyPaddedForward.
    """
    def __call__(self, x, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, x_gate=None):
        """
        Args:
            x: Input [B, H, M]
            d_f_real: Diagonal factors real part [N, N]
            d_f_imag: Diagonal factors imag part [N, N]
            twiddle_factors_real: Real part [H, N, L]
            twiddle_factors_imag: Imag part [H, N, L]
            M: Input sequence length
            x_gate: Optional gating [B, H, M]
        """
        # Combine d_f real/imag into complex
        d_f = mx.array(d_f_real, dtype=mx.float32) + 1j * mx.array(d_f_imag, dtype=mx.float32)
        d_f = d_f.astype(mx.complex64)

        return super().__call__(x, d_f, twiddle_factors_real, twiddle_factors_imag, M, x_gate)


# Singleton instances
_BUTTERFLY_PADDED_BF16_64 = None
_BUTTERFLY_PADDED_BF16_32 = None


def butterfly_padded_bf16_forward(x, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, x_gate=None):
    """
    Butterfly padded forward pass with separate d_f real/imag (function API).

    Args:
        x: Input [B, H, M] (real values)
        d_f_real: Diagonal factors real part [N, N]
        d_f_imag: Diagonal factors imag part [N, N]
        twiddle_factors_real: Real part [H, N, L]
        twiddle_factors_imag: Imag part [H, N, L]
        M: Input sequence length
        x_gate: Optional gating [B, H, M]

    Returns:
        tuple: (out_real, out_imag) each [B, H, N, L]
    """
    global _BUTTERFLY_PADDED_BF16_64, _BUTTERFLY_PADDED_BF16_32

    N = d_f_real.shape[0]

    if N == 64:
        if _BUTTERFLY_PADDED_BF16_64 is None:
            _BUTTERFLY_PADDED_BF16_64 = ButterflyPaddedBf16Forward(N=64)
        return _BUTTERFLY_PADDED_BF16_64(x, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, x_gate)
    elif N == 32:
        if _BUTTERFLY_PADDED_BF16_32 is None:
            _BUTTERFLY_PADDED_BF16_32 = ButterflyPaddedBf16Forward(N=32)
        return _BUTTERFLY_PADDED_BF16_32(x, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, x_gate)
    else:
        module = ButterflyPaddedBf16Forward(N=N)
        return module(x, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, x_gate)
