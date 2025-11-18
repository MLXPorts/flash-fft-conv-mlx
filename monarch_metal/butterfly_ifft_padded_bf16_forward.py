"""
Butterfly IFFT padded forward with separate d_f real/imag (bf16/fp16 variant) - MLX Metal implementation.

Inherits from ButterflyIfftPaddedForward.
"""

import mlx.core as mx
from .butterfly_ifft_padded import ButterflyIfftPaddedForward


class ButterflyIfftPaddedBf16Forward(ButterflyIfftPaddedForward):
    """
    Butterfly IFFT padded forward with separate d_f real/imag (bf16/fp16 variant).
    Inherits from ButterflyIfftPaddedForward.
    """
    def __call__(self, x_real, x_imag, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, out_gate=None):
        """
        Args:
            x_real: Real part [B, H, N, L]
            x_imag: Imag part [B, H, N, L]
            d_f_real: Diagonal factors real part [N, N]
            d_f_imag: Diagonal factors imag part [N, N]
            twiddle_factors_real: Real part [H, N, L]
            twiddle_factors_imag: Imag part [H, N, L]
            M: Padded output sequence length
            out_gate: Optional gating [B, H, M]
        """
        # Combine d_f real/imag into complex
        d_f = mx.array(d_f_real, dtype=mx.float32) + 1j * mx.array(d_f_imag, dtype=mx.float32)
        d_f = d_f.astype(mx.complex64)

        return super().__call__(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M, out_gate)


# Singleton instances
_BUTTERFLY_IFFT_PADDED_BF16_64 = None
_BUTTERFLY_IFFT_PADDED_BF16_32 = None


def butterfly_ifft_padded_bf16_forward(x_real, x_imag, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, out_gate=None):
    """
    Butterfly IFFT padded forward pass with separate d_f real/imag (function API).

    Args:
        x_real: Real part [B, H, N, L]
        x_imag: Imag part [B, H, N, L]
        d_f_real: Diagonal factors real part [N, N]
        d_f_imag: Diagonal factors imag part [N, N]
        twiddle_factors_real: Real part [H, N, L]
        twiddle_factors_imag: Imag part [H, N, L]
        M: Padded output sequence length
        out_gate: Optional gating [B, H, M]

    Returns:
        out: Real part only [B, H, M]
    """
    global _BUTTERFLY_IFFT_PADDED_BF16_64, _BUTTERFLY_IFFT_PADDED_BF16_32

    N = x_real.shape[2]

    if N == 64:
        if _BUTTERFLY_IFFT_PADDED_BF16_64 is None:
            _BUTTERFLY_IFFT_PADDED_BF16_64 = ButterflyIfftPaddedBf16Forward(N=64)
        return _BUTTERFLY_IFFT_PADDED_BF16_64(x_real, x_imag, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, out_gate)
    elif N == 32:
        if _BUTTERFLY_IFFT_PADDED_BF16_32 is None:
            _BUTTERFLY_IFFT_PADDED_BF16_32 = ButterflyIfftPaddedBf16Forward(N=32)
        return _BUTTERFLY_IFFT_PADDED_BF16_32(x_real, x_imag, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, out_gate)
    else:
        module = ButterflyIfftPaddedBf16Forward(N=N)
        return module(x_real, x_imag, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, out_gate)
