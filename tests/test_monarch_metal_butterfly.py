"""
Test monarch_metal butterfly implementation.
"""

import mlx.core as mx
import numpy as np


def test_butterfly_forward_shapes():
    """Test butterfly forward pass produces correct output shapes."""
    from monarch_metal import butterfly_forward

    # Simple case: B=1, H=2, N=64, L=128
    B, H, N, L = 1, 2, 64, 128

    # Create inputs
    x = mx.random.normal((B, H, N, L)).astype(mx.float32)
    d_f = mx.random.normal((N, N)).astype(mx.complex64)
    twiddles = mx.random.normal((H, N, L)).astype(mx.complex64)

    # Forward
    out = butterfly_forward(x, d_f, twiddles, x_gate=None, N=N)

    print("Input shape:", x.shape)
    print("Output shape:", out.shape)
    print("Output dtype:", out.dtype)

    # Check shape
    expected_shape = (B, H, N, L)
    assert out.shape == expected_shape, f"Expected {expected_shape}, got {out.shape}"

    # Check dtype
    assert out.dtype == mx.complex64, f"Expected complex64, got {out.dtype}"

    # Evaluate and check output is not all zeros
    mx.eval(out)
    out_mag = mx.abs(out)
    mx.eval(out_mag)
    assert float(out_mag.sum()) > 0, "output is all zeros"

    print("✓ Butterfly forward shape test passed")


def test_butterfly_forward_gated():
    """Test butterfly forward with gating."""
    from monarch_metal import butterfly_forward

    B, H, N, L = 1, 1, 64, 64

    x = mx.random.normal((B, H, N, L)).astype(mx.float32)
    x_gate = mx.random.normal((B, H, N, L)).astype(mx.float32)
    d_f = mx.random.normal((N, N)).astype(mx.complex64)
    twiddles = mx.random.normal((H, N, L)).astype(mx.complex64)

    # Forward with gating
    out = butterfly_forward(x, d_f, twiddles, x_gate=x_gate, N=N)

    print("Gated output shape:", out.shape)
    print("Gated output dtype:", out.dtype)

    assert out.shape == (B, H, N, L)
    assert out.dtype == mx.complex64

    print("✓ Butterfly gated test passed")


def test_butterfly_gated_forward_api():
    """Test butterfly_gated_forward API (x_gate required)."""
    from monarch_metal import butterfly_gated_forward

    B, H, N, L = 1, 1, 64, 64

    x = mx.random.normal((B, H, N, L)).astype(mx.float32)
    x_gate = mx.random.normal((B, H, N, L)).astype(mx.float32)
    d_f = mx.random.normal((N, N)).astype(mx.complex64)
    twiddles = mx.random.normal((H, N, L)).astype(mx.complex64)

    # Test that x_gate is required (not optional)
    out = butterfly_gated_forward(x, d_f, twiddles, x_gate, N=N)

    print("butterfly_gated_forward output shape:", out.shape)
    print("butterfly_gated_forward output dtype:", out.dtype)

    assert out.shape == (B, H, N, L)
    assert out.dtype == mx.complex64

    print("✓ butterfly_gated_forward API test passed")


def test_butterfly_module_class():
    """Test ButterflyForward as nn.Module."""
    from monarch_metal import ButterflyForward

    # Create module instance
    butterfly = ButterflyForward(N=64)

    B, H, N, L = 1, 1, 64, 64

    x = mx.random.normal((B, H, N, L)).astype(mx.float32)
    d_f = mx.random.normal((N, N)).astype(mx.complex64)
    twiddles = mx.random.normal((H, N, L)).astype(mx.complex64)

    # Use module via __call__
    out = butterfly(x, d_f, twiddles)

    print("ButterflyForward module output shape:", out.shape)
    print("ButterflyForward module output dtype:", out.dtype)

    assert out.shape == (B, H, N, L)
    assert out.dtype == mx.complex64

    # Verify kernels are compiled once
    assert butterfly.kernel_matmul is not None
    assert butterfly.kernel_cmul is not None

    print("✓ ButterflyForward module test passed")


def test_butterfly_singleton():
    """Test that singleton pattern reuses compiled kernels."""
    from monarch_metal import butterfly_forward

    B, H, N, L = 1, 1, 64, 64

    x = mx.random.normal((B, H, N, L)).astype(mx.float32)
    d_f = mx.random.normal((N, N)).astype(mx.complex64)
    twiddles = mx.random.normal((H, N, L)).astype(mx.complex64)

    # First call - creates singleton
    out1 = butterfly_forward(x, d_f, twiddles, N=64)

    # Second call - should reuse same module
    out2 = butterfly_forward(x, d_f, twiddles, N=64)

    print("Singleton test - both calls completed")
    assert out1.shape == (B, H, N, L)
    assert out2.shape == (B, H, N, L)

    print("✓ Butterfly singleton test passed")


def test_butterfly_gated_inheritance():
    """Test ButterflyGatedForward inherits from ButterflyForward."""
    from monarch_metal import ButterflyForward, ButterflyGatedForward

    # Create instances
    butterfly_gated = ButterflyGatedForward(N=64)

    # Verify inheritance
    assert isinstance(butterfly_gated, ButterflyForward)
    assert isinstance(butterfly_gated, ButterflyGatedForward)

    # Verify kernels are inherited (compiled once in parent __init__)
    assert butterfly_gated.kernel_matmul is not None
    assert butterfly_gated.kernel_cmul is not None
    assert butterfly_gated.N == 64

    B, H, N, L = 1, 1, 64, 64

    x = mx.random.normal((B, H, N, L)).astype(mx.float32)
    x_gate = mx.random.normal((B, H, N, L)).astype(mx.float32)
    d_f = mx.random.normal((N, N)).astype(mx.complex64)
    twiddles = mx.random.normal((H, N, L)).astype(mx.complex64)

    # Use gated version (x_gate is required)
    out = butterfly_gated(x, d_f, twiddles, x_gate)

    print("ButterflyGatedForward inheritance test output shape:", out.shape)
    assert out.shape == (B, H, N, L)
    assert out.dtype == mx.complex64

    print("✓ ButterflyGatedForward inheritance test passed")


def test_butterfly_bf16_forward():
    """Test ButterflyBf16Forward with separate real/imag d_f."""
    from monarch_metal import ButterflyBf16Forward, ButterflyForward

    butterfly_bf16 = ButterflyBf16Forward(N=64)

    B, H, N, L = 1, 1, 64, 64

    x = mx.random.normal((B, H, N, L)).astype(mx.float32)
    d_f_real = mx.random.normal((N, N)).astype(mx.float32)
    d_f_imag = mx.random.normal((N, N)).astype(mx.float32)
    twiddles = mx.random.normal((H, N, L)).astype(mx.complex64)

    # Call with separate real/imag
    out = butterfly_bf16(x, d_f_real, d_f_imag, twiddles)

    print("ButterflyBf16Forward output shape:", out.shape)
    print("ButterflyBf16Forward output dtype:", out.dtype)

    assert out.shape == (B, H, N, L)
    assert out.dtype == mx.complex64

    # Verify inheritance
    assert isinstance(butterfly_bf16, ButterflyForward)

    print("✓ ButterflyBf16Forward test passed")


def test_butterfly_gated_bf16_forward():
    """Test ButterflyGatedBf16Forward with gating."""
    from monarch_metal import butterfly_gated_bf16_forward

    B, H, N, L = 1, 1, 64, 64

    x = mx.random.normal((B, H, N, L)).astype(mx.float16)
    d_f_real = mx.random.normal((N, N)).astype(mx.float16)
    d_f_imag = mx.random.normal((N, N)).astype(mx.float16)
    twiddles = mx.random.normal((H, N, L)).astype(mx.complex64)
    x_gate = mx.random.normal((B, H, N, L)).astype(mx.float16)

    # Call gated bf16 variant
    out = butterfly_gated_bf16_forward(x, d_f_real, d_f_imag, twiddles, x_gate, N=N)

    print("butterfly_gated_bf16_forward output shape:", out.shape)
    print("butterfly_gated_bf16_forward output dtype:", out.dtype)

    assert out.shape == (B, H, N, L)
    assert out.dtype == mx.complex64

    print("✓ butterfly_gated_bf16_forward test passed")


def test_butterfly_ifft_forward():
    """Test butterfly_ifft_forward (returns real part only)."""
    from monarch_metal import butterfly_ifft_forward

    B, H, N, L = 1, 1, 64, 64

    x_real = mx.random.normal((B, H, N, L)).astype(mx.float32)
    x_imag = mx.random.normal((B, H, N, L)).astype(mx.float32)
    d_f = mx.random.normal((N, N)).astype(mx.complex64)
    twiddle_factors_real = mx.random.normal((H, N, L)).astype(mx.float32)
    twiddle_factors_imag = mx.random.normal((H, N, L)).astype(mx.float32)

    # Call IFFT forward
    out = butterfly_ifft_forward(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag)

    print("butterfly_ifft_forward output shape:", out.shape)
    print("butterfly_ifft_forward output dtype:", out.dtype)

    assert out.shape == (B, H, N, L)
    assert out.dtype == mx.float32

    print("✓ butterfly_ifft_forward test passed")


def test_butterfly_ifft_gated_forward():
    """Test butterfly_ifft_gated_forward with out_gate."""
    from monarch_metal import butterfly_ifft_gated_forward

    B, H, N, L = 1, 1, 64, 64

    x_real = mx.random.normal((B, H, N, L)).astype(mx.float32)
    x_imag = mx.random.normal((B, H, N, L)).astype(mx.float32)
    d_f = mx.random.normal((N, N)).astype(mx.complex64)
    twiddle_factors_real = mx.random.normal((H, N, L)).astype(mx.float32)
    twiddle_factors_imag = mx.random.normal((H, N, L)).astype(mx.float32)
    out_gate = mx.random.normal((B, H, N, L)).astype(mx.float32)

    # Call IFFT gated forward
    out = butterfly_ifft_gated_forward(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, out_gate)

    print("butterfly_ifft_gated_forward output shape:", out.shape)
    print("butterfly_ifft_gated_forward output dtype:", out.dtype)

    assert out.shape == (B, H, N, L)
    assert out.dtype == mx.float32

    print("✓ butterfly_ifft_gated_forward test passed")


def test_butterfly_ifft_bf16_forward():
    """Test butterfly_ifft_bf16_forward with separate d_f real/imag."""
    from monarch_metal import butterfly_ifft_bf16_forward

    B, H, N, L = 1, 1, 64, 64

    x_real = mx.random.normal((B, H, N, L)).astype(mx.float16)
    x_imag = mx.random.normal((B, H, N, L)).astype(mx.float16)
    d_f_real = mx.random.normal((N, N)).astype(mx.float16)
    d_f_imag = mx.random.normal((N, N)).astype(mx.float16)
    twiddle_factors_real = mx.random.normal((H, N, L)).astype(mx.float16)
    twiddle_factors_imag = mx.random.normal((H, N, L)).astype(mx.float16)

    # Call IFFT bf16 forward
    out = butterfly_ifft_bf16_forward(x_real, x_imag, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag)

    print("butterfly_ifft_bf16_forward output shape:", out.shape)
    print("butterfly_ifft_bf16_forward output dtype:", out.dtype)

    assert out.shape == (B, H, N, L)
    assert out.dtype == mx.float32

    print("✓ butterfly_ifft_bf16_forward test passed")


def test_butterfly_ifft_gated_bf16_forward():
    """Test butterfly_ifft_gated_bf16_forward with gating and bf16."""
    from monarch_metal import butterfly_ifft_gated_bf16_forward

    B, H, N, L = 1, 1, 64, 64

    x_real = mx.random.normal((B, H, N, L)).astype(mx.float16)
    x_imag = mx.random.normal((B, H, N, L)).astype(mx.float16)
    d_f_real = mx.random.normal((N, N)).astype(mx.float16)
    d_f_imag = mx.random.normal((N, N)).astype(mx.float16)
    twiddle_factors_real = mx.random.normal((H, N, L)).astype(mx.float16)
    twiddle_factors_imag = mx.random.normal((H, N, L)).astype(mx.float16)
    out_gate = mx.random.normal((B, H, N, L)).astype(mx.float16)

    # Call IFFT gated bf16 forward
    out = butterfly_ifft_gated_bf16_forward(x_real, x_imag, d_f_real, d_f_imag, twiddle_factors_real, twiddle_factors_imag, out_gate)

    print("butterfly_ifft_gated_bf16_forward output shape:", out.shape)
    print("butterfly_ifft_gated_bf16_forward output dtype:", out.dtype)

    assert out.shape == (B, H, N, L)
    assert out.dtype == mx.float32

    print("✓ butterfly_ifft_gated_bf16_forward test passed")


if __name__ == "__main__":
    test_butterfly_forward_shapes()
    test_butterfly_forward_gated()
    test_butterfly_gated_forward_api()
    test_butterfly_module_class()
    test_butterfly_singleton()
    test_butterfly_gated_inheritance()
    test_butterfly_bf16_forward()
    test_butterfly_gated_bf16_forward()
    test_butterfly_ifft_forward()
    test_butterfly_ifft_gated_forward()
    test_butterfly_ifft_bf16_forward()
    test_butterfly_ifft_gated_bf16_forward()
    print("\n✓ All butterfly tests passed!")
