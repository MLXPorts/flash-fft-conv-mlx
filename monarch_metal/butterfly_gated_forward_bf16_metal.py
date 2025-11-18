"""
Butterfly FFT forward pass with required gating - BFloat16 Metal variant.

Inherits from ButterflyForwardBF16Metal but requires x_gate parameter.
Uses Metal bfloat type for precision.
"""

import mlx.core as mx
from .butterfly_forward_bf16_metal import ButterflyForwardBF16Metal


class ButterflyGatedForwardBF16Metal(ButterflyForwardBF16Metal):
    """
    Butterfly FFT forward pass with required gating (bfloat16 Metal precision).

    Inherits all functionality from ButterflyForwardBF16Metal but requires x_gate parameter.
    """
    def __call__(self, x, d_f, twiddles, x_gate):
        """
        Butterfly FFT forward pass with required gating (bfloat16).

        Args:
            x: Input tensor [B, H, N, L] (real values, bfloat16)
            d_f: Diagonal factors [N, N, 2] (complex [real, imag], bfloat16)
            twiddles: Twiddle factors [H, N, L, 2] (complex [real, imag], bfloat16)
            x_gate: Gating tensor [B, H, N, L] (real, bfloat16) - REQUIRED

        Returns:
            out: [B, H, N, L, 2] (complex [real, imag], bfloat16)
        """
        # Call parent class with x_gate
        return super().__call__(x, d_f, twiddles, x_gate=x_gate)


# Singleton instances
_BUTTERFLY_GATED_BF16_METAL_64 = None
_BUTTERFLY_GATED_BF16_METAL_32 = None


def butterfly_gated_forward_bf16_metal(x, d_f, twiddles, x_gate, N=64):
    """
    Butterfly FFT forward pass with gating (x_gate required, bfloat16 Metal precision).

    Uses Metal bfloat type:
    - Real values: bfloat16
    - Complex values: complex_bfloat_t (2 x bfloat16)

    Args:
        x: Input tensor [B, H, N, L] (real values, bfloat16)
        d_f: Diagonal factors [N, N, 2] (complex [real, imag], bfloat16)
        twiddles: Twiddle factors [H, N, L, 2] (complex [real, imag], bfloat16)
        x_gate: Gating tensor [B, H, N, L] (real, bfloat16) - REQUIRED
        N: Matrix size (32 or 64)

    Returns:
        out: [B, H, N, L, 2] (complex [real, imag], bfloat16)
    """
    global _BUTTERFLY_GATED_BF16_METAL_64, _BUTTERFLY_GATED_BF16_METAL_32

    if N == 64:
        if _BUTTERFLY_GATED_BF16_METAL_64 is None:
            _BUTTERFLY_GATED_BF16_METAL_64 = ButterflyGatedForwardBF16Metal(N=64)
        return _BUTTERFLY_GATED_BF16_METAL_64(x, d_f, twiddles, x_gate)
    elif N == 32:
        if _BUTTERFLY_GATED_BF16_METAL_32 is None:
            _BUTTERFLY_GATED_BF16_METAL_32 = ButterflyGatedForwardBF16Metal(N=32)
        return _BUTTERFLY_GATED_BF16_METAL_32(x, d_f, twiddles, x_gate)
    else:
        module = ButterflyGatedForwardBF16Metal(N=N)
        return module(x, d_f, twiddles, x_gate)
