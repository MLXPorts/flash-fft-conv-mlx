"""
Butterfly padded forward with required x_gate parameter - FP16 variant.

Inherits from ButterflyPaddedForwardFP16.
Matches CUDA precision exactly using float16.
"""

import mlx.core as mx
from .butterfly_padded_fp16 import ButterflyPaddedForwardFP16


class ButterflyPaddedGatedForwardFP16(ButterflyPaddedForwardFP16):
    """
    Butterfly padded forward with required x_gate parameter (float16 precision).
    Inherits from ButterflyPaddedForwardFP16.
    """
    def __call__(self, x, d_f, twiddles, M, x_gate):
        """
        Butterfly padded forward pass with required gating (float16).

        Args:
            x: Input [B, H, M] (real values, float16)
            d_f: Diagonal factors [N, N, 2] (complex [real, imag], float16)
            twiddles: Twiddle factors [H, N, L, 2] (complex [real, imag], float16)
            M: Input sequence length
            x_gate: Gating [B, H, M] (real, float16) - REQUIRED

        Returns:
            out: [B, H, N, L, 2] (complex [real, imag], float16)
        """
        return super().__call__(x, d_f, twiddles, M, x_gate=x_gate)


# Singleton instances
_BUTTERFLY_PADDED_GATED_FP16_64 = None
_BUTTERFLY_PADDED_GATED_FP16_32 = None


def butterfly_padded_gated_forward_fp16(x, d_f, twiddles, M, x_gate, N=64):
    """
    Butterfly padded forward pass with required gating (float16 precision).

    Matches CUDA precision exactly:
    - Real values: float16
    - Complex values: complex_half_t (2 x float16)

    Args:
        x: Input [B, H, M] (real values, float16)
        d_f: Diagonal factors [N, N, 2] (complex [real, imag], float16)
        twiddles: Twiddle factors [H, N, L, 2] (complex [real, imag], float16)
        M: Input sequence length
        x_gate: Gating [B, H, M] (real, float16) - REQUIRED
        N: Matrix size (32 or 64)

    Returns:
        out: [B, H, N, L, 2] (complex [real, imag], float16)
    """
    global _BUTTERFLY_PADDED_GATED_FP16_64, _BUTTERFLY_PADDED_GATED_FP16_32

    if N == 64:
        if _BUTTERFLY_PADDED_GATED_FP16_64 is None:
            _BUTTERFLY_PADDED_GATED_FP16_64 = ButterflyPaddedGatedForwardFP16(N=64)
        return _BUTTERFLY_PADDED_GATED_FP16_64(x, d_f, twiddles, M, x_gate)
    elif N == 32:
        if _BUTTERFLY_PADDED_GATED_FP16_32 is None:
            _BUTTERFLY_PADDED_GATED_FP16_32 = ButterflyPaddedGatedForwardFP16(N=32)
        return _BUTTERFLY_PADDED_GATED_FP16_32(x, d_f, twiddles, M, x_gate)
    else:
        module = ButterflyPaddedGatedForwardFP16(N=N)
        return module(x, d_f, twiddles, M, x_gate)
