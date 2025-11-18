"""
Butterfly FFT forward pass with required gating - FP16 variant.

Inherits from ButterflyForwardFP16 but requires x_gate parameter.
Matches CUDA precision exactly using float16.
"""

import mlx.core as mx
from .butterfly_forward_fp16 import ButterflyForwardFP16


class ButterflyGatedForwardFP16(ButterflyForwardFP16):
    """
    Butterfly FFT forward pass with required gating (float16 precision).

    Inherits all functionality from ButterflyForwardFP16 but requires x_gate parameter.
    """
    def __call__(self, x, d_f, twiddles, x_gate):
        """
        Butterfly FFT forward pass with required gating (float16).

        Args:
            x: Input tensor [B, H, N, L] (real values, float16)
            d_f: Diagonal factors [N, N, 2] (complex [real, imag], float16)
            twiddles: Twiddle factors [H, N, L, 2] (complex [real, imag], float16)
            x_gate: Gating tensor [B, H, N, L] (real, float16) - REQUIRED

        Returns:
            out: [B, H, N, L, 2] (complex [real, imag], float16)
        """
        # Call parent class with x_gate
        return super().__call__(x, d_f, twiddles, x_gate=x_gate)


# Singleton instances
_BUTTERFLY_GATED_FP16_64 = None
_BUTTERFLY_GATED_FP16_32 = None


def butterfly_gated_forward_fp16(x, d_f, twiddles, x_gate, N=64):
    """
    Butterfly FFT forward pass with gating (x_gate required, float16 precision).

    Matches CUDA precision exactly:
    - Real values: float16
    - Complex values: complex_half_t (2 x float16)

    Args:
        x: Input tensor [B, H, N, L] (real values, float16)
        d_f: Diagonal factors [N, N, 2] (complex [real, imag], float16)
        twiddles: Twiddle factors [H, N, L, 2] (complex [real, imag], float16)
        x_gate: Gating tensor [B, H, N, L] (real, float16) - REQUIRED
        N: Matrix size (32 or 64)

    Returns:
        out: [B, H, N, L, 2] (complex [real, imag], float16)
    """
    global _BUTTERFLY_GATED_FP16_64, _BUTTERFLY_GATED_FP16_32

    if N == 64:
        if _BUTTERFLY_GATED_FP16_64 is None:
            _BUTTERFLY_GATED_FP16_64 = ButterflyGatedForwardFP16(N=64)
        return _BUTTERFLY_GATED_FP16_64(x, d_f, twiddles, x_gate)
    elif N == 32:
        if _BUTTERFLY_GATED_FP16_32 is None:
            _BUTTERFLY_GATED_FP16_32 = ButterflyGatedForwardFP16(N=32)
        return _BUTTERFLY_GATED_FP16_32(x, d_f, twiddles, x_gate)
    else:
        module = ButterflyGatedForwardFP16(N=N)
        return module(x, d_f, twiddles, x_gate)
