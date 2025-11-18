"""
Butterfly IFFT padded forward with required out_gate parameter - FP16 variant.

Inherits from ButterflyIfftPaddedForwardFP16.
Matches CUDA precision exactly using float16.
"""

import mlx.core as mx
from .butterfly_ifft_padded_fp16 import ButterflyIfftPaddedForwardFP16


class ButterflyIfftPaddedGatedForwardFP16(ButterflyIfftPaddedForwardFP16):
    """
    Butterfly IFFT padded forward with required out_gate parameter (float16 precision).
    Inherits from ButterflyIfftPaddedForwardFP16.
    """
    def __call__(self, x, d_f, twiddles, M, out_gate):
        """
        Butterfly IFFT padded forward pass with required gating (float16).

        Args:
            x: Input [B, H, N, L, 2] (complex [real, imag], float16)
            d_f: Diagonal factors [N, N, 2] (complex [real, imag], float16)
            twiddles: Twiddle factors [H, N, L, 2] (complex [real, imag], float16)
            M: Padded output sequence length
            out_gate: Gating [B, H, M] (real, float16) - REQUIRED

        Returns:
            out: Real part only [B, H, M] (float16)
        """
        return super().__call__(x, d_f, twiddles, M, out_gate=out_gate)


# Singleton instances
_BUTTERFLY_IFFT_PADDED_GATED_FP16_64 = None
_BUTTERFLY_IFFT_PADDED_GATED_FP16_32 = None


def butterfly_ifft_padded_gated_forward_fp16(x, d_f, twiddles, M, out_gate, N=64):
    """
    Butterfly IFFT padded forward pass with required gating (float16 precision).

    Matches CUDA precision exactly:
    - Real values: float16
    - Complex values: complex_half_t (2 x float16)

    Args:
        x: Input [B, H, N, L, 2] (complex [real, imag], float16)
        d_f: Diagonal factors [N, N, 2] (complex [real, imag], float16)
        twiddles: Twiddle factors [H, N, L, 2] (complex [real, imag], float16)
        M: Padded output sequence length
        out_gate: Gating [B, H, M] (real, float16) - REQUIRED
        N: Matrix size (32 or 64)

    Returns:
        out: Real part only [B, H, M] (float16)
    """
    global _BUTTERFLY_IFFT_PADDED_GATED_FP16_64, _BUTTERFLY_IFFT_PADDED_GATED_FP16_32

    if N == 64:
        if _BUTTERFLY_IFFT_PADDED_GATED_FP16_64 is None:
            _BUTTERFLY_IFFT_PADDED_GATED_FP16_64 = ButterflyIfftPaddedGatedForwardFP16(N=64)
        return _BUTTERFLY_IFFT_PADDED_GATED_FP16_64(x, d_f, twiddles, M, out_gate)
    elif N == 32:
        if _BUTTERFLY_IFFT_PADDED_GATED_FP16_32 is None:
            _BUTTERFLY_IFFT_PADDED_GATED_FP16_32 = ButterflyIfftPaddedGatedForwardFP16(N=32)
        return _BUTTERFLY_IFFT_PADDED_GATED_FP16_32(x, d_f, twiddles, M, out_gate)
    else:
        module = ButterflyIfftPaddedGatedForwardFP16(N=N)
        return module(x, d_f, twiddles, M, out_gate)
