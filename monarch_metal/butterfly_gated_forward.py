"""
Butterfly FFT forward pass with required gating - MLX Metal implementation.

Inherits from ButterflyForward but requires x_gate parameter.
"""

import mlx.core as mx
from .butterfly_forward import ButterflyForward


class ButterflyGatedForward(ButterflyForward):
    """
    Butterfly FFT forward pass with required gating.

    Inherits all functionality from ButterflyForward but requires x_gate parameter.
    """
    def __call__(self, x, d_f, twiddles, x_gate):
        """
        Butterfly FFT forward pass with required gating.

        Args:
            x: Input tensor [B, H, N, L] (real values, float32)
            d_f: Diagonal factors [N, N] (complex64)
            twiddles: Twiddle factors [H, N, L] (complex64)
            x_gate: Gating tensor [B, H, N, L] (real, float32) - REQUIRED

        Returns:
            out: [B, H, N, L] (complex64)
        """
        # Call parent class with x_gate
        return super().__call__(x, d_f, twiddles, x_gate=x_gate)


# Singleton instances
_BUTTERFLY_GATED_64 = None
_BUTTERFLY_GATED_32 = None


def butterfly_gated_forward(x, d_f, twiddles, x_gate, N=64):
    """
    Butterfly FFT forward pass with gating (x_gate required).

    Matches monarch_cuda API: butterfly_gated_forward(x, d_f, twiddle, x_gate)

    Args:
        x: Input tensor [B, H, N, L] (real values, float32)
        d_f: Diagonal factors [N, N] (complex64)
        twiddles: Twiddle factors [H, N, L] (complex64)
        x_gate: Gating tensor [B, H, N, L] (real, float32) - REQUIRED
        N: Matrix size (32 or 64)

    Returns:
        out: [B, H, N, L] (complex64)
    """
    global _BUTTERFLY_GATED_64, _BUTTERFLY_GATED_32

    if N == 64:
        if _BUTTERFLY_GATED_64 is None:
            _BUTTERFLY_GATED_64 = ButterflyGatedForward(N=64)
        return _BUTTERFLY_GATED_64(x, d_f, twiddles, x_gate)
    elif N == 32:
        if _BUTTERFLY_GATED_32 is None:
            _BUTTERFLY_GATED_32 = ButterflyGatedForward(N=32)
        return _BUTTERFLY_GATED_32(x, d_f, twiddles, x_gate)
    else:
        module = ButterflyGatedForward(N=N)
        return module(x, d_f, twiddles, x_gate)
