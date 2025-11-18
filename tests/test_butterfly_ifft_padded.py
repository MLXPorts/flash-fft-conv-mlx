"""
Test butterfly_ifft_padded Metal implementation.
"""

import mlx.core as mx
import numpy as np


def test_butterfly_ifft_padded_basic():
    """Test butterfly_ifft_padded basic functionality."""
    from monarch_metal import butterfly_ifft_padded_forward

    B, H, N, L = 1, 1, 64, 64
    M = 128  # Pad to longer sequence

    x_real = mx.random.normal((B, H, N, L)).astype(mx.float32)
    x_imag = mx.random.normal((B, H, N, L)).astype(mx.float32)
    d_f = mx.random.normal((N, N)).astype(mx.complex64)
    twiddle_factors_real = mx.random.normal((H, N, L)).astype(mx.float32)
    twiddle_factors_imag = mx.random.normal((H, N, L)).astype(mx.float32)

    out = butterfly_ifft_padded_forward(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M)

    print(f"Output shape: {out.shape}")
    print(f"Output dtype: {out.dtype}")

    assert out.shape == (B, H, M), f"Expected shape ({B}, {H}, {M}), got {out.shape}"
    assert out.dtype == mx.float32, f"Expected float32, got {out.dtype}"

    # Verify output is not all zeros
    mx.eval(out)
    assert float(mx.abs(out).sum()) > 0, "Output is all zeros"

    print("✓ Basic butterfly_ifft_padded test passed")


def test_butterfly_ifft_padded_with_gating():
    """Test butterfly_ifft_padded with out_gate."""
    from monarch_metal import butterfly_ifft_padded_forward

    B, H, N, L = 1, 2, 64, 32
    M = 100

    x_real = mx.random.normal((B, H, N, L)).astype(mx.float32)
    x_imag = mx.random.normal((B, H, N, L)).astype(mx.float32)
    d_f = mx.random.normal((N, N)).astype(mx.complex64)
    twiddle_factors_real = mx.random.normal((H, N, L)).astype(mx.float32)
    twiddle_factors_imag = mx.random.normal((H, N, L)).astype(mx.float32)
    out_gate = mx.random.normal((B, H, M)).astype(mx.float32)

    out = butterfly_ifft_padded_forward(
        x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M, out_gate=out_gate
    )

    print(f"Gated output shape: {out.shape}")
    print(f"Gated output dtype: {out.dtype}")

    assert out.shape == (B, H, M)
    assert out.dtype == mx.float32

    mx.eval(out)
    assert float(mx.abs(out).sum()) > 0, "Gated output is all zeros"

    print("✓ Gated butterfly_ifft_padded test passed")


def test_butterfly_ifft_padded_truncate():
    """Test butterfly_ifft_padded with M < N*L (truncation)."""
    from monarch_metal import butterfly_ifft_padded_forward

    B, H, N, L = 1, 1, 32, 64
    M = 1024  # N*L = 2048, so M < N*L means truncation

    x_real = mx.random.normal((B, H, N, L)).astype(mx.float32)
    x_imag = mx.random.normal((B, H, N, L)).astype(mx.float32)
    d_f = mx.random.normal((N, N)).astype(mx.complex64)
    twiddle_factors_real = mx.random.normal((H, N, L)).astype(mx.float32)
    twiddle_factors_imag = mx.random.normal((H, N, L)).astype(mx.float32)

    out = butterfly_ifft_padded_forward(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M)

    print(f"Truncated output shape: {out.shape}")
    assert out.shape == (B, H, M)
    assert out.dtype == mx.float32

    print("✓ Truncation butterfly_ifft_padded test passed")


def test_butterfly_ifft_padded_N32():
    """Test butterfly_ifft_padded with N=32."""
    from monarch_metal import butterfly_ifft_padded_forward

    B, H, N, L = 2, 3, 32, 32
    M = 64

    x_real = mx.random.normal((B, H, N, L)).astype(mx.float32)
    x_imag = mx.random.normal((B, H, N, L)).astype(mx.float32)
    d_f = mx.random.normal((N, N)).astype(mx.complex64)
    twiddle_factors_real = mx.random.normal((H, N, L)).astype(mx.float32)
    twiddle_factors_imag = mx.random.normal((H, N, L)).astype(mx.float32)

    out = butterfly_ifft_padded_forward(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M)

    print(f"N=32 output shape: {out.shape}")
    assert out.shape == (B, H, M)
    assert out.dtype == mx.float32

    mx.eval(out)
    assert float(mx.abs(out).sum()) > 0

    print("✓ N=32 butterfly_ifft_padded test passed")


def test_butterfly_ifft_padded_class():
    """Test ButterflyIfftPaddedForward class directly."""
    from monarch_metal import ButterflyIfftPaddedForward

    butterfly_ifft_padded = ButterflyIfftPaddedForward(N=64)

    B, H, N, L = 1, 1, 64, 64
    M = 128

    x_real = mx.random.normal((B, H, N, L)).astype(mx.float32)
    x_imag = mx.random.normal((B, H, N, L)).astype(mx.float32)
    d_f = mx.random.normal((N, N)).astype(mx.complex64)
    twiddle_factors_real = mx.random.normal((H, N, L)).astype(mx.float32)
    twiddle_factors_imag = mx.random.normal((H, N, L)).astype(mx.float32)

    out = butterfly_ifft_padded(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M)

    print(f"Class output shape: {out.shape}")
    assert out.shape == (B, H, M)
    assert out.dtype == mx.float32

    # Verify kernels are compiled
    assert butterfly_ifft_padded.kernel_cmul is not None
    assert butterfly_ifft_padded.kernel_matmul is not None
    assert butterfly_ifft_padded.kernel_copy is not None

    print("✓ ButterflyIfftPaddedForward class test passed")


def test_butterfly_ifft_padded_singleton():
    """Test singleton pattern reuses compiled kernels."""
    from monarch_metal import butterfly_ifft_padded_forward

    B, H, N, L = 1, 1, 64, 32
    M = 64

    x_real = mx.random.normal((B, H, N, L)).astype(mx.float32)
    x_imag = mx.random.normal((B, H, N, L)).astype(mx.float32)
    d_f = mx.random.normal((N, N)).astype(mx.complex64)
    twiddle_factors_real = mx.random.normal((H, N, L)).astype(mx.float32)
    twiddle_factors_imag = mx.random.normal((H, N, L)).astype(mx.float32)

    # First call - creates singleton
    out1 = butterfly_ifft_padded_forward(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M)

    # Second call - should reuse same module
    out2 = butterfly_ifft_padded_forward(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M)

    print("Singleton test - both calls completed")
    assert out1.shape == (B, H, M)
    assert out2.shape == (B, H, M)

    print("✓ Singleton butterfly_ifft_padded test passed")


def test_butterfly_ifft_padded_different_batch_sizes():
    """Test with different batch and head dimensions."""
    from monarch_metal import butterfly_ifft_padded_forward

    test_configs = [
        (1, 1, 64, 64, 128),
        (2, 1, 64, 32, 100),
        (1, 4, 64, 64, 256),
        (4, 2, 32, 32, 64),
    ]

    for B, H, N, L, M in test_configs:
        x_real = mx.random.normal((B, H, N, L)).astype(mx.float32)
        x_imag = mx.random.normal((B, H, N, L)).astype(mx.float32)
        d_f = mx.random.normal((N, N)).astype(mx.complex64)
        twiddle_factors_real = mx.random.normal((H, N, L)).astype(mx.float32)
        twiddle_factors_imag = mx.random.normal((H, N, L)).astype(mx.float32)

        out = butterfly_ifft_padded_forward(x_real, x_imag, d_f, twiddle_factors_real, twiddle_factors_imag, M)

        assert out.shape == (B, H, M), f"Config {(B, H, N, L, M)}: Expected {(B, H, M)}, got {out.shape}"
        assert out.dtype == mx.float32

        mx.eval(out)

        print(f"✓ Config B={B}, H={H}, N={N}, L={L}, M={M} passed")

    print("✓ All batch size configurations passed")


if __name__ == "__main__":
    test_butterfly_ifft_padded_basic()
    test_butterfly_ifft_padded_with_gating()
    test_butterfly_ifft_padded_truncate()
    test_butterfly_ifft_padded_N32()
    test_butterfly_ifft_padded_class()
    test_butterfly_ifft_padded_singleton()
    test_butterfly_ifft_padded_different_batch_sizes()
    print("\n✓ All butterfly_ifft_padded tests passed!")
