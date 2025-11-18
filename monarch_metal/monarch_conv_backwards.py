"""
Monarch convolution backward passes - MLX Metal implementations.

NOTE: MLX uses automatic differentiation rather than explicit backward passes.
These functions are provided for API compatibility with monarch_cuda, but
users should use mx.grad() or mx.value_and_grad() for gradient computation.
"""

import mlx.core as mx


def monarch_conv_backward(*args, **kwargs):
    """
    Monarch convolution backward pass.

    NOTE: MLX uses automatic differentiation. Use mx.grad() instead.
    This function is provided only for API compatibility.
    """
    raise NotImplementedError(
        "MLX uses automatic differentiation via mx.grad() or mx.value_and_grad(). "
        "Explicit backward passes are not needed. Wrap your forward pass with mx.grad()."
    )


def monarch_conv_backward_r2r(*args, **kwargs):
    """Monarch convolution backward (r2r variant). Use mx.grad() instead."""
    raise NotImplementedError("Use mx.grad() for automatic differentiation in MLX")


def monarch_conv_backward_16_16_16(*args, **kwargs):
    """Monarch convolution backward (16_16_16 variant). Use mx.grad() instead."""
    raise NotImplementedError("Use mx.grad() for automatic differentiation in MLX")


def monarch_conv_backward_32_16_16(*args, **kwargs):
    """Monarch convolution backward (32_16_16 variant). Use mx.grad() instead."""
    raise NotImplementedError("Use mx.grad() for automatic differentiation in MLX")


def monarch_conv_backward_16_32_32(*args, **kwargs):
    """Monarch convolution backward (16_32_32 variant). Use mx.grad() instead."""
    raise NotImplementedError("Use mx.grad() for automatic differentiation in MLX")


def monarch_conv_backward_32_32_32(*args, **kwargs):
    """Monarch convolution backward (32_32_32 variant). Use mx.grad() instead."""
    raise NotImplementedError("Use mx.grad() for automatic differentiation in MLX")


def monarch_conv_backward_16_16_16_complex(*args, **kwargs):
    """Monarch convolution backward (16_16_16 complex variant). Use mx.grad() instead."""
    raise NotImplementedError("Use mx.grad() for automatic differentiation in MLX")


def monarch_conv_backward_32_16_16_complex(*args, **kwargs):
    """Monarch convolution backward (32_16_16 complex variant). Use mx.grad() instead."""
    raise NotImplementedError("Use mx.grad() for automatic differentiation in MLX")


def monarch_conv_backward_16_32_32_complex(*args, **kwargs):
    """Monarch convolution backward (16_32_32 complex variant). Use mx.grad() instead."""
    raise NotImplementedError("Use mx.grad() for automatic differentiation in MLX")


def monarch_conv_backward_32_32_32_complex(*args, **kwargs):
    """Monarch convolution backward (32_32_32 complex variant). Use mx.grad() instead."""
    raise NotImplementedError("Use mx.grad() for automatic differentiation in MLX")
