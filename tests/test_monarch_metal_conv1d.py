"""
Test monarch_metal conv1d implementation.
"""

import mlx.core as mx
import numpy as np


def test_conv1d_forward_simple():
    """Test forward pass with simple known values."""
    from monarch_metal import conv1d_forward

    # Simple case: B=1, D=2, L=5, K=3, padding=1
    B, D, L, K = 1, 2, 5, 3
    padding = 1

    # Create simple inputs
    u = mx.ones((B, D, L), dtype=mx.float32)
    weights = mx.ones((D, K), dtype=mx.float32)
    bias = mx.zeros((D,), dtype=mx.float32)

    out = conv1d_forward(u, weights, bias, padding, is_bhl=True)

    # L_out = L + 2*padding - K + 1 = 5 + 2 - 3 + 1 = 5
    print("Input shape:", u.shape)
    print("Output shape:", out.shape)
    print("Output:", out)

    # Check output shape
    assert out.shape == (B, D, 5), f"Expected shape {(B, D, 5)}, got {out.shape}"

    # With all ones and kernel size 3, padding 1:
    # - At edges: 2 valid positions (padding fills with 0)
    # - In middle: 3 valid positions
    # Expected: [2, 3, 3, 3, 2] for each channel

    expected = mx.array([[[2, 3, 3, 3, 2], [2, 3, 3, 3, 2]]], dtype=mx.float32)
    assert mx.allclose(out, expected), f"Expected {expected}, got {out}"

    print("✓ Forward pass test passed")


def test_conv1d_backward():
    """Test backward pass with gradient check."""
    from monarch_metal import conv1d_forward, conv1d_backward

    B, D, L, K = 2, 3, 8, 3
    padding = 1

    # Random inputs
    u = mx.random.normal((B, D, L))
    weights = mx.random.normal((D, K))
    bias = mx.random.normal((D,))

    # Forward
    out = conv1d_forward(u, weights, bias, padding, is_bhl=True)

    # Fake gradient
    dout = mx.random.normal(out.shape)

    # Backward
    du, dw, db = conv1d_backward(dout, u, weights, bias, padding, is_bhl=True)

    print("Output shape:", out.shape)
    print("du shape:", du.shape)
    print("dw shape:", dw.shape)
    print("db shape:", db.shape)

    # Check gradient shapes
    assert du.shape == u.shape, f"du shape mismatch: {du.shape} vs {u.shape}"
    assert dw.shape == weights.shape, f"dw shape mismatch: {dw.shape} vs {weights.shape}"
    assert db.shape == bias.shape, f"db shape mismatch: {db.shape} vs {bias.shape}"

    # Check gradients are not all zeros
    assert mx.abs(du).sum() > 0, "du is all zeros"
    assert mx.abs(dw).sum() > 0, "dw is all zeros"
    assert mx.abs(db).sum() > 0, "db is all zeros"

    print("✓ Backward pass test passed")


def test_conv1d_k3_optimization():
    """Test K=3 fast path."""
    from monarch_metal import conv1d_forward

    B, D, L, K = 1, 4, 10, 3
    padding = 1

    u = mx.random.normal((B, D, L))
    weights = mx.random.normal((D, K))
    bias = mx.random.normal((D,))

    # Should use K=3 fast path
    out = conv1d_forward(u, weights, bias, padding, is_bhl=True)

    print("K=3 optimization test - shape:", out.shape)

    # L_out = 10 + 2 - 3 + 1 = 10
    assert out.shape == (B, D, 10), f"Expected shape {(B, D, 10)}, got {out.shape}"

    print("✓ K=3 optimization test passed")


def test_conv1d_blh_layout():
    """Test BLH layout."""
    from monarch_metal import conv1d_forward

    B, D, L, K = 2, 3, 8, 3
    padding = 1

    # BLH layout: (B, L, D)
    u_blh = mx.random.normal((B, L, D))
    # Weights for BLH: (K, D)
    weights_blh = mx.random.normal((K, D))
    bias = mx.random.normal((D,))

    out = conv1d_forward(u_blh, weights_blh, bias, padding, is_bhl=False)

    print("BLH output shape:", out.shape)

    # Should return BLH: (B, L_out, D)
    L_out = L + 2 * padding - K + 1
    assert out.shape == (B, L_out, D), f"Expected shape {(B, L_out, D)}, got {out.shape}"

    print("✓ BLH layout test passed")


if __name__ == "__main__":
    test_conv1d_forward_simple()
    test_conv1d_backward()
    test_conv1d_k3_optimization()
    test_conv1d_blh_layout()
    print("\n✓ All tests passed!")
