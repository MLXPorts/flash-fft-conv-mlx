"""
Butterfly IFFT padded forward with required out_gate parameter - MLX Metal implementation.

Inherits from ButterflyIfftPaddedForward.
"""

import mlx.core as mx
from .butterfly_ifft_padded import ButterflyIfftPaddedForward


class ButterflyIfftPaddedGatedForward(ButterflyIfftPaddedForward):
    """
    Butterfly IFFT padded forward with required out_gate parameter.
    Inherits from ButterflyIfftPaddedForward.
    """
    def __call__(self, x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M, out_gate):
        """
        Args:
            x_real: Real part [B, H, N, L]
            x_imag: Imag part [B, H, N, L]
            d_f: Diagonal factors [N, N] (complex64)
            twiddle_factors_real: Real part [H, N, L]
            twiddle_factors_imag: Imag part [H, N, L]
            M: Padded output sequence length
            out_gate: Gating [B, H, M] - REQUIRED
        """
        return super().__call__(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M, out_gate=out_gate)


# Singleton instances
_BUTTERFLY_IFFT_PADDED_GATED_64 = None
_BUTTERFLY_IFFT_PADDED_GATED_32 = None


def butterfly_ifft_padded_gated_forward(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M, out_gate):
    """
    Butterfly IFFT padded forward pass with required gating (function API).

    Args:
        x_real: Real part [B, H, N, L]
        x_imag: Imag part [B, H, N, L]
        d_f: Diagonal factors [N, N] (complex64)
        twiddle_factors_real: Real part [H, N, L]
        twiddle_factors_imag: Imag part [H, N, L]
        M: Padded output sequence length
        out_gate: Gating [B, H, M] - REQUIRED

    Returns:
        out: Real part only [B, H, M]
    """
    global _BUTTERFLY_IFFT_PADDED_GATED_64, _BUTTERFLY_IFFT_PADDED_GATED_32

    N = x_real.shape[2]

    if N == 64:
        if _BUTTERFLY_IFFT_PADDED_GATED_64 is None:
            _BUTTERFLY_IFFT_PADDED_GATED_64 = ButterflyIfftPaddedGatedForward(N=64)
        return _BUTTERFLY_IFFT_PADDED_GATED_64(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M, out_gate)
    elif N == 32:
        if _BUTTERFLY_IFFT_PADDED_GATED_32 is None:
            _BUTTERFLY_IFFT_PADDED_GATED_32 = ButterflyIfftPaddedGatedForward(N=32)
        return _BUTTERFLY_IFFT_PADDED_GATED_32(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M, out_gate)
    else:
        module = ButterflyIfftPaddedGatedForward(N=N)
        return module(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M, out_gate)
