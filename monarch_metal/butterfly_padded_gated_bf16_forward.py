"""
Butterfly padded forward with separate d_f real/imag and required x_gate - MLX Metal implementation.

Inherits from ButterflyPaddedBf16Forward.
"""

import mlx.core as mx
from .butterfly_padded_bf16_forward import ButterflyPaddedBf16Forward


class ButterflyPaddedGatedBf16Forward(ButterflyPaddedBf16Forward):
    """
    Butterfly padded forward with separate d_f real/imag and required x_gate.
    Inherits from ButterflyPaddedBf16Forward.
    """
    def __call__(self, x, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, x_gate):
        """
        Args:
            x: Input [B, H, M]
            d_f_real: Diagonal factors real part [N, N]
            d_f_imag: Diagonal factors imag part [N, N]
            twiddle_factors_real: Real part [H, N, L]
            twiddle_factors_imag: Imag part [H, N, L]
            M: Input sequence length
            x_gate: Gating [B, H, M] - REQUIRED
        """
        return super().__call__(x, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, x_gate=x_gate)


# Singleton instances
_BUTTERFLY_PADDED_GATED_BF16_64 = None
_BUTTERFLY_PADDED_GATED_BF16_32 = None


def butterfly_padded_gated_bf16_forward(x, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, x_gate):
    """
    Butterfly padded forward pass with separate d_f real/imag and required gating (function API).

    Args:
        x: Input [B, H, M] (real values)
        d_f_real: Diagonal factors real part [N, N]
        d_f_imag: Diagonal factors imag part [N, N]
        twiddle_factors_real: Real part [H, N, L]
        twiddle_factors_imag: Imag part [H, N, L]
        M: Input sequence length
        x_gate: Gating [B, H, M] - REQUIRED

    Returns:
        tuple: (out_real, out_imag) each [B, H, N, L]
    """
    global _BUTTERFLY_PADDED_GATED_BF16_64, _BUTTERFLY_PADDED_GATED_BF16_32

    N = d_f_real.shape[0]

    if N == 64:
        if _BUTTERFLY_PADDED_GATED_BF16_64 is None:
            _BUTTERFLY_PADDED_GATED_BF16_64 = ButterflyPaddedGatedBf16Forward(N=64)
        return _BUTTERFLY_PADDED_GATED_BF16_64(x, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, x_gate)
    elif N == 32:
        if _BUTTERFLY_PADDED_GATED_BF16_32 is None:
            _BUTTERFLY_PADDED_GATED_BF16_32 = ButterflyPaddedGatedBf16Forward(N=32)
        return _BUTTERFLY_PADDED_GATED_BF16_32(x, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, x_gate)
    else:
        module = ButterflyPaddedGatedBf16Forward(N=N)
        return module(x, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, x_gate)
