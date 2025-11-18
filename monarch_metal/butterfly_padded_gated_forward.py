"""
Butterfly padded forward with required x_gate parameter - MLX Metal implementation.

Inherits from ButterflyPaddedForward.
"""

import mlx.core as mx
from .butterfly_padded import ButterflyPaddedForward


class ButterflyPaddedGatedForward(ButterflyPaddedForward):
    """
    Butterfly padded forward with required x_gate parameter.
    Inherits from ButterflyPaddedForward.
    """
    def __call__(self, x, d_f, twiddle_factors_real, twiddle_factors_imag, M, x_gate):
        """
        Args:
            x: Input [B, H, M]
            d_f: Diagonal factors [N, N] (complex64)
            twiddle_factors_real: Real part [H, N, L]
            twiddle_factors_imag: Imag part [H, N, L]
            M: Input sequence length
            x_gate: Gating [B, H, M] - REQUIRED
        """
        return super().__call__(x, d_f, twiddle_factors_real, twiddle_factors_imag, M, x_gate=x_gate)


# Singleton instances
_BUTTERFLY_PADDED_GATED_64 = None
_BUTTERFLY_PADDED_GATED_32 = None


def butterfly_padded_gated_forward(x, d_f, twiddle_factors_real, twiddle_factors_imag, M, x_gate):
    """
    Butterfly padded forward pass with required gating (function API).

    Args:
        x: Input [B, H, M] (real values)
        d_f: Diagonal factors [N, N] (complex64)
        twiddle_factors_real: Real part [H, N, L]
        twiddle_factors_imag: Imag part [H, N, L]
        M: Input sequence length
        x_gate: Gating [B, H, M] - REQUIRED

    Returns:
        tuple: (out_real, out_imag) each [B, H, N, L]
    """
    global _BUTTERFLY_PADDED_GATED_64, _BUTTERFLY_PADDED_GATED_32

    N = d_f.shape[0]

    if N == 64:
        if _BUTTERFLY_PADDED_GATED_64 is None:
            _BUTTERFLY_PADDED_GATED_64 = ButterflyPaddedGatedForward(N=64)
        return _BUTTERFLY_PADDED_GATED_64(x, d_f, twiddle_factors_real, twiddle_factors_imag, M, x_gate)
    elif N == 32:
        if _BUTTERFLY_PADDED_GATED_32 is None:
            _BUTTERFLY_PADDED_GATED_32 = ButterflyPaddedGatedForward(N=32)
        return _BUTTERFLY_PADDED_GATED_32(x, d_f, twiddle_factors_real, twiddle_factors_imag, M, x_gate)
    else:
        module = ButterflyPaddedGatedForward(N=N)
        return module(x, d_f, twiddle_factors_real, twiddle_factors_imag, M, x_gate)
