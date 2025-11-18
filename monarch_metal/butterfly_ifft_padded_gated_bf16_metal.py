"""
Butterfly IFFT padded forward with required out_gate parameter - BF16Metal variant.

Inherits from ButterflyIfftPaddedForwardBF16Metal.
Matches CUDA precision exactly using bfloat16.
"""

import mlx.core as mx
from .butterfly_ifft_padded_bf16_metal import ButterflyIfftPaddedForwardBF16Metal


class ButterflyIfftPaddedGatedForwardBF16Metal(ButterflyIfftPaddedForwardBF16Metal):
    """
    Butterfly IFFT padded forward with required out_gate parameter (bbfloat16 precision).
    Inherits from ButterflyIfftPaddedForwardBF16Metal.
    """
    def __call__(self, x, d_f, twiddles, M, out_gate):
        """
        Butterfly IFFT padded forward pass with required gating (bfloat16).

        Args:
            x: Input [B, H, N, L, 2] (complex [real, imag], bfloat16)
            d_f: Diagonal factors [N, N, 2] (complex [real, imag], bfloat16)
            twiddles: Twiddle factors [H, N, L, 2] (complex [real, imag], bfloat16)
            M: Padded output sequence length
            out_gate: Gating [B, H, M] (real, bfloat16) - REQUIRED

        Returns:
            out: Real part only [B, H, M] (bfloat16)
        """
        return super().__call__(x, d_f, twiddles, M, out_gate=out_gate)


# Singleton instances
_BUTTERFLY_IFFT_PADDED_GATED_BF16Metal_64 = None
_BUTTERFLY_IFFT_PADDED_GATED_BF16Metal_32 = None


def butterfly_ifft_padded_gated_forward_bf16_metal(x, d_f, twiddles, M, out_gate, N=64):
    """
    Butterfly IFFT padded forward pass with required gating (bbfloat16 precision).

    Matches CUDA precision exactly:
    - Real values: bfloat16
    - Complex values: complex_bfloat_t (2 x bfloat16)

    Args:
        x: Input [B, H, N, L, 2] (complex [real, imag], bfloat16)
        d_f: Diagonal factors [N, N, 2] (complex [real, imag], bfloat16)
        twiddles: Twiddle factors [H, N, L, 2] (complex [real, imag], bfloat16)
        M: Padded output sequence length
        out_gate: Gating [B, H, M] (real, bfloat16) - REQUIRED
        N: Matrix size (32 or 64)

    Returns:
        out: Real part only [B, H, M] (bfloat16)
    """
    global _BUTTERFLY_IFFT_PADDED_GATED_BF16Metal_64, _BUTTERFLY_IFFT_PADDED_GATED_BF16Metal_32

    if N == 64:
        if _BUTTERFLY_IFFT_PADDED_GATED_BF16Metal_64 is None:
            _BUTTERFLY_IFFT_PADDED_GATED_BF16Metal_64 = ButterflyIfftPaddedGatedForwardBF16Metal(N=64)
        return _BUTTERFLY_IFFT_PADDED_GATED_BF16Metal_64(x, d_f, twiddles, M, out_gate)
    elif N == 32:
        if _BUTTERFLY_IFFT_PADDED_GATED_BF16Metal_32 is None:
            _BUTTERFLY_IFFT_PADDED_GATED_BF16Metal_32 = ButterflyIfftPaddedGatedForwardBF16Metal(N=32)
        return _BUTTERFLY_IFFT_PADDED_GATED_BF16Metal_32(x, d_f, twiddles, M, out_gate)
    else:
        module = ButterflyIfftPaddedGatedForwardBF16Metal(N=N)
        return module(x, d_f, twiddles, M, out_gate)
