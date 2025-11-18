"""
Butterfly padded forward with required x_gate parameter - BF16Metal variant.

Inherits from ButterflyPaddedForwardBF16Metal.
Matches CUDA precision exactly using bfloat16.
"""

import mlx.core as mx
from .butterfly_padded_bf16_metal import ButterflyPaddedForwardBF16Metal


class ButterflyPaddedGatedForwardBF16Metal(ButterflyPaddedForwardBF16Metal):
    """
    Butterfly padded forward with required x_gate parameter (bbfloat16 precision).
    Inherits from ButterflyPaddedForwardBF16Metal.
    """
    def __call__(self, x, d_f, twiddles, M, x_gate):
        """
        Butterfly padded forward pass with required gating (bfloat16).

        Args:
            x: Input [B, H, M] (real values, bfloat16)
            d_f: Diagonal factors [N, N, 2] (complex [real, imag], bfloat16)
            twiddles: Twiddle factors [H, N, L, 2] (complex [real, imag], bfloat16)
            M: Input sequence length
            x_gate: Gating [B, H, M] (real, bfloat16) - REQUIRED

        Returns:
            out: [B, H, N, L, 2] (complex [real, imag], bfloat16)
        """
        return super().__call__(x, d_f, twiddles, M, x_gate=x_gate)


# Singleton instances
_BUTTERFLY_PADDED_GATED_BF16Metal_64 = None
_BUTTERFLY_PADDED_GATED_BF16Metal_32 = None


def butterfly_padded_gated_forward_bf16_metal(x, d_f, twiddles, M, x_gate, N=64):
    """
    Butterfly padded forward pass with required gating (bbfloat16 precision).

    Matches CUDA precision exactly:
    - Real values: bfloat16
    - Complex values: complex_bfloat_t (2 x bfloat16)

    Args:
        x: Input [B, H, M] (real values, bfloat16)
        d_f: Diagonal factors [N, N, 2] (complex [real, imag], bfloat16)
        twiddles: Twiddle factors [H, N, L, 2] (complex [real, imag], bfloat16)
        M: Input sequence length
        x_gate: Gating [B, H, M] (real, bfloat16) - REQUIRED
        N: Matrix size (32 or 64)

    Returns:
        out: [B, H, N, L, 2] (complex [real, imag], bfloat16)
    """
    global _BUTTERFLY_PADDED_GATED_BF16Metal_64, _BUTTERFLY_PADDED_GATED_BF16Metal_32

    if N == 64:
        if _BUTTERFLY_PADDED_GATED_BF16Metal_64 is None:
            _BUTTERFLY_PADDED_GATED_BF16Metal_64 = ButterflyPaddedGatedForwardBF16Metal(N=64)
        return _BUTTERFLY_PADDED_GATED_BF16Metal_64(x, d_f, twiddles, M, x_gate)
    elif N == 32:
        if _BUTTERFLY_PADDED_GATED_BF16Metal_32 is None:
            _BUTTERFLY_PADDED_GATED_BF16Metal_32 = ButterflyPaddedGatedForwardBF16Metal(N=32)
        return _BUTTERFLY_PADDED_GATED_BF16Metal_32(x, d_f, twiddles, M, x_gate)
    else:
        module = ButterflyPaddedGatedForwardBF16Metal(N=N)
        return module(x, d_f, twiddles, M, x_gate)
