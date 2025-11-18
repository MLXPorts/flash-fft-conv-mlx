"""
Monarch Metal - MLX Metal implementations of monarch_cuda functions.

Drop-in replacement for monarch_cuda with identical API.

Module organization:
- Classes (PEP naming): Conv1dForward, Conv1dBackward, ButterflyForward, etc.
- Function wrappers (backward compat): conv1d_forward, conv1d_backward, etc.
"""

from .conv1d_forward import Conv1dForward, conv1d_forward
from .conv1d_backward import Conv1dBackward, conv1d_backward

# Monarch convolution
from .monarch_conv_forward import MonarchConvForward, monarch_conv_forward
from .monarch_conv_variants import (
    monarch_conv_forward_r2r,
    monarch_conv_forward_16_16_16,
    monarch_conv_forward_32_16_16,
    monarch_conv_forward_16_32_32,
    monarch_conv_forward_32_32_32,
    monarch_conv_forward_16_16_16_complex,
    monarch_conv_forward_32_16_16_complex,
    monarch_conv_forward_16_32_32_complex,
    monarch_conv_forward_32_32_32_complex,
    monarch_conv_forward_32_32_32_complex_truncated,
)
from .monarch_conv_backwards import (
    monarch_conv_backward,
    monarch_conv_backward_r2r,
    monarch_conv_backward_16_16_16,
    monarch_conv_backward_32_16_16,
    monarch_conv_backward_16_32_32,
    monarch_conv_backward_32_32_32,
    monarch_conv_backward_16_16_16_complex,
    monarch_conv_backward_32_16_16_complex,
    monarch_conv_backward_16_32_32_complex,
    monarch_conv_backward_32_32_32_complex,
)

# Butterfly forward variants
from .butterfly_forward import ButterflyForward, butterfly_forward
from .butterfly_gated_forward import ButterflyGatedForward, butterfly_gated_forward
from .butterfly_bf16_forward import ButterflyBf16Forward, butterfly_bf16_forward
from .butterfly_gated_bf16_forward import ButterflyGatedBf16Forward, butterfly_gated_bf16_forward

# Butterfly float16 variants
from .butterfly_forward_fp16 import ButterflyForwardFP16, butterfly_forward_fp16
from .butterfly_gated_forward_fp16 import ButterflyGatedForwardFP16, butterfly_gated_forward_fp16
from .butterfly_ifft_forward_fp16 import ButterflyIfftForwardFP16, butterfly_ifft_forward_fp16
from .butterfly_padded_fp16 import ButterflyPaddedForwardFP16, butterfly_padded_forward_fp16
from .butterfly_padded_gated_fp16 import ButterflyPaddedGatedForwardFP16, butterfly_padded_gated_forward_fp16
from .butterfly_ifft_padded_fp16 import ButterflyIfftPaddedForwardFP16, butterfly_ifft_padded_forward_fp16
from .butterfly_ifft_padded_gated_fp16 import ButterflyIfftPaddedGatedForwardFP16, butterfly_ifft_padded_gated_forward_fp16

# Butterfly bfloat16 Metal variants
from .butterfly_forward_bf16_metal import ButterflyForwardBF16Metal, butterfly_forward_bf16_metal
from .butterfly_gated_forward_bf16_metal import ButterflyGatedForwardBF16Metal, butterfly_gated_forward_bf16_metal
from .butterfly_ifft_forward_bf16_metal import ButterflyIfftForwardBF16Metal, butterfly_ifft_forward_bf16_metal
from .butterfly_padded_bf16_metal import ButterflyPaddedForwardBF16Metal, butterfly_padded_forward_bf16_metal
from .butterfly_padded_gated_bf16_metal import ButterflyPaddedGatedForwardBF16Metal, butterfly_padded_gated_forward_bf16_metal
from .butterfly_ifft_padded_bf16_metal import ButterflyIfftPaddedForwardBF16Metal, butterfly_ifft_padded_forward_bf16_metal
from .butterfly_ifft_padded_gated_bf16_metal import ButterflyIfftPaddedGatedForwardBF16Metal, butterfly_ifft_padded_gated_forward_bf16_metal

# Butterfly padded variants
from .butterfly_padded import ButterflyPaddedForward, butterfly_padded_forward
from .butterfly_padded_bf16_forward import ButterflyPaddedBf16Forward, butterfly_padded_bf16_forward
from .butterfly_padded_gated_forward import ButterflyPaddedGatedForward, butterfly_padded_gated_forward
from .butterfly_padded_gated_bf16_forward import ButterflyPaddedGatedBf16Forward, butterfly_padded_gated_bf16_forward

# Butterfly IFFT padded variants
from .butterfly_ifft_padded import ButterflyIfftPaddedForward, butterfly_ifft_padded_forward
from .butterfly_ifft_padded_bf16_forward import ButterflyIfftPaddedBf16Forward, butterfly_ifft_padded_bf16_forward
from .butterfly_ifft_padded_gated_forward import ButterflyIfftPaddedGatedForward, butterfly_ifft_padded_gated_forward
from .butterfly_ifft_padded_gated_bf16_forward import ButterflyIfftPaddedGatedBf16Forward, butterfly_ifft_padded_gated_bf16_forward

# Butterfly IFFT variants (Metal kernel implementations from butterfly_forward.py)
from .butterfly_forward import (
    ButterflyIfftForward,
    butterfly_ifft_forward,
    butterfly_ifft_gated_forward,
    butterfly_ifft_bf16_forward,
    butterfly_ifft_gated_bf16_forward
)

__all__ = [
    # Classes (primary API, PEP naming)
    'Conv1dForward',
    'Conv1dBackward',
    'ButterflyForward',
    'ButterflyGatedForward',
    'ButterflyBf16Forward',
    'ButterflyGatedBf16Forward',
    'ButterflyPaddedForward',
    'ButterflyPaddedBf16Forward',
    'ButterflyPaddedGatedForward',
    'ButterflyPaddedGatedBf16Forward',
    'ButterflyIfftPaddedForward',
    'ButterflyIfftPaddedBf16Forward',
    'ButterflyIfftPaddedGatedForward',
    'ButterflyIfftPaddedGatedBf16Forward',
    'ButterflyIfftForward',
    'MonarchConvForward',
    # Function wrappers (backward compatibility)
    'conv1d_forward',
    'conv1d_backward',
    'monarch_conv_forward',
    # Monarch variant forwards
    'monarch_conv_forward_r2r',
    'monarch_conv_forward_16_16_16',
    'monarch_conv_forward_32_16_16',
    'monarch_conv_forward_16_32_32',
    'monarch_conv_forward_32_32_32',
    'monarch_conv_forward_16_16_16_complex',
    'monarch_conv_forward_32_16_16_complex',
    'monarch_conv_forward_16_32_32_complex',
    'monarch_conv_forward_32_32_32_complex',
    'monarch_conv_forward_32_32_32_complex_truncated',
    # Monarch variant backwards
    'monarch_conv_backward',
    'monarch_conv_backward_r2r',
    'monarch_conv_backward_16_16_16',
    'monarch_conv_backward_32_16_16',
    'monarch_conv_backward_16_32_32',
    'monarch_conv_backward_32_32_32',
    'monarch_conv_backward_16_16_16_complex',
    'monarch_conv_backward_32_16_16_complex',
    'monarch_conv_backward_16_32_32_complex',
    'monarch_conv_backward_32_32_32_complex',
    # Butterfly variants
    'butterfly_forward',
    'butterfly_gated_forward',
    'butterfly_bf16_forward',
    'butterfly_gated_bf16_forward',
    # Butterfly IFFT variants (Metal kernel implementations)
    'butterfly_ifft_forward',
    'butterfly_ifft_gated_forward',
    'butterfly_ifft_bf16_forward',
    'butterfly_ifft_gated_bf16_forward',
    # Butterfly padded
    'butterfly_padded_forward',
    'butterfly_padded_bf16_forward',
    'butterfly_padded_gated_forward',
    'butterfly_padded_gated_bf16_forward',
    # Butterfly IFFT padded
    'butterfly_ifft_padded_forward',
    'butterfly_ifft_padded_bf16_forward',
    'butterfly_ifft_padded_gated_forward',
    'butterfly_ifft_padded_gated_bf16_forward',
    # Butterfly float16 (FP16) variants
    'ButterflyForwardFP16',
    'butterfly_forward_fp16',
    'ButterflyGatedForwardFP16',
    'butterfly_gated_forward_fp16',
    'ButterflyIfftForwardFP16',
    'butterfly_ifft_forward_fp16',
    'ButterflyPaddedForwardFP16',
    'butterfly_padded_forward_fp16',
    'ButterflyPaddedGatedForwardFP16',
    'butterfly_padded_gated_forward_fp16',
    'ButterflyIfftPaddedForwardFP16',
    'butterfly_ifft_padded_forward_fp16',
    'ButterflyIfftPaddedGatedForwardFP16',
    'butterfly_ifft_padded_gated_forward_fp16',
    # Butterfly bfloat16 Metal variants
    'ButterflyForwardBF16Metal',
    'butterfly_forward_bf16_metal',
    'ButterflyGatedForwardBF16Metal',
    'butterfly_gated_forward_bf16_metal',
    'ButterflyIfftForwardBF16Metal',
    'butterfly_ifft_forward_bf16_metal',
    'ButterflyPaddedForwardBF16Metal',
    'butterfly_padded_forward_bf16_metal',
    'ButterflyPaddedGatedForwardBF16Metal',
    'butterfly_padded_gated_forward_bf16_metal',
    'ButterflyIfftPaddedForwardBF16Metal',
    'butterfly_ifft_padded_forward_bf16_metal',
    'ButterflyIfftPaddedGatedForwardBF16Metal',
    'butterfly_ifft_padded_gated_forward_bf16_metal'
]
