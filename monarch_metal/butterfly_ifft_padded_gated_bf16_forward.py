"""
Butterfly IFFT padded forward with separate d_f real/imag and required out_gate - MLX Metal implementation.

Inherits from ButterflyIfftPaddedBf16Forward.
"""

import mlx.core as mx
from .butterfly_ifft_padded_bf16_forward import ButterflyIfftPaddedBf16Forward


class ButterflyIfftPaddedGatedBf16Forward(ButterflyIfftPaddedBf16Forward):
    """
    Butterfly IFFT padded forward with separate d_f real/imag and required out_gate.
    Inherits from ButterflyIfftPaddedBf16Forward.
    """
    def __call__(self, x_real, x_imag, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, out_gate):
        """
        Args:
            x_real: Real part [B, H, N, L]
            x_imag: Imag part [B, H, N, L]
            d_f_real: Diagonal factors real part [N, N]
            d_f_imag: Diagonal factors imag part [N, N]
            twiddle_factors_real: Real part [H, N, L]
            twiddle_factors_imag: Imag part [H, N, L]
            M: Padded output sequence length
            out_gate: Gating [B, H, M] - REQUIRED
        """
        return super().__call__(x_real, x_imag, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, out_gate=out_gate)


# Singleton instances
_BUTTERFLY_IFFT_PADDED_GATED_BF16_64 = None
_BUTTERFLY_IFFT_PADDED_GATED_BF16_32 = None


def butterfly_ifft_padded_gated_bf16_forward(x_real, x_imag, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, out_gate):
    """
    Butterfly IFFT padded forward pass with separate d_f real/imag and required gating (function API).

    Args:
        x_real: Real part [B, H, N, L]
        x_imag: Imag part [B, H, N, L]
        d_f_real: Diagonal factors real part [N, N]
        d_f_imag: Diagonal factors imag part [N, N]
        twiddle_factors_real: Real part [H, N, L]
        twiddle_factors_imag: Imag part [H, N, L]
        M: Padded output sequence length
        out_gate: Gating [B, H, M] - REQUIRED

    Returns:
        out: Real part only [B, H, M]
    """
    global _BUTTERFLY_IFFT_PADDED_GATED_BF16_64, _BUTTERFLY_IFFT_PADDED_GATED_BF16_32

    N = x_real.shape[2]

    if N == 64:
        if _BUTTERFLY_IFFT_PADDED_GATED_BF16_64 is None:
            _BUTTERFLY_IFFT_PADDED_GATED_BF16_64 = ButterflyIfftPaddedGatedBf16Forward(N=64)
        return _BUTTERFLY_IFFT_PADDED_GATED_BF16_64(x_real, x_imag, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, out_gate)
    elif N == 32:
        if _BUTTERFLY_IFFT_PADDED_GATED_BF16_32 is None:
            _BUTTERFLY_IFFT_PADDED_GATED_BF16_32 = ButterflyIfftPaddedGatedBf16Forward(N=32)
        return _BUTTERFLY_IFFT_PADDED_GATED_BF16_32(x_real, x_imag, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, out_gate)
    else:
        module = ButterflyIfftPaddedGatedBf16Forward(N=N)
        return module(x_real, x_imag, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, M, out_gate)
