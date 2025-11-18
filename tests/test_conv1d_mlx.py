"""
Test MLX conv1d implementation against expected behavior.
"""

import mlx.core as mx
import numpy as np


def test_conv1d_forward_simple():
    """Test forward pass with simple known values."""
    # Simple case: B=1, D=2, L=5, K=3, padding=1
    B, D, L, K = 1, 2, 5, 3
    padding = 1

    # Create simple inputs
    u = mx.ones((B, D, L), dtype=mx.float32)
    weights = mx.ones((D, K), dtype=mx.float32)
    bias = mx.zeros((D,), dtype=mx.float32)

    from mlx_flashfftconv.conv1d_mlx import conv1d_mlx

    out = conv1d_mlx(u, weights, bias, padding, is_bhl=True)

    # With all ones and kernel size 3, padding 1:
    # - At edges: 2 valid positions (padding fills with 0)
    # - In middle: 3 valid positions
    # Expected: [2, 3, 3, 3, 2] for each channel

    print("Input shape:", u.shape)
    print("Output shape:", out.shape)
    print("Output:", out)

    # Check output shape
    assert out.shape == (B, D, L), f"Expected shape {(B, D, L)}, got {out.shape}"

    # Check edge values (should be 2.0)
    assert mx.allclose(out[0, :, 0], mx.array([2.0, 2.0])), "Edge values incorrect"
    assert mx.allclose(out[0, :, -1], mx.array([2.0, 2.0])), "Edge values incorrect"

    # Check middle values (should be 3.0)
    assert mx.allclose(out[0, :, 2], mx.array([3.0, 3.0])), "Middle values incorrect"

    print("✓ Forward pass test passed")


def test_conv1d_backward():
    """Test backward pass with gradient check."""
    from mlx_flashfftconv.conv1d_mlx import conv1d_mlx

    B, D, L, K = 2, 3, 8, 3
    padding = 1

    # Random inputs
    u = mx.random.normal((B, D, L))
    weights = mx.random.normal((D, K))
    bias = mx.random.normal((D,))

    # Compute with autograd
    def loss_fn(u, w, b):
        out = conv1d_mlx(u, w, b, padding, is_bhl=True)
        return mx.sum(out * out)  # Simple L2 loss

    # Get gradients
    loss, grads = mx.value_and_grad(loss_fn, argnums=(0, 1, 2))(u, weights, bias)

    du, dw, db = grads

    print("Loss:", loss)
    print("du shape:", du.shape)
    print("dw shape:", dw.shape)
    print("db shape:", db.shape)

    # Check gradient shapes
    assert du.shape == u.shape, f"du shape mismatch: {du.shape} vs {u.shape}"
    assert dw.shape == weights.shape, f"dw shape mismatch: {dw.shape} vs {weights.shape}"
    assert db.shape == bias.shape, f"db shape mismatch: {db.shape} vs {bias.shape}"

    # Check gradients are not all zeros (backward actually ran)
    assert mx.abs(du).sum() > 0, "du is all zeros"
    assert mx.abs(dw).sum() > 0, "dw is all zeros"
    assert mx.abs(db).sum() > 0, "db is all zeros"

    print("✓ Backward pass test passed")


def test_conv1d_numerical_gradient():
    """Numerical gradient check (finite differences)."""
    from mlx_flashfftconv.conv1d_mlx import conv1d_mlx

    B, D, L, K = 1, 2, 4, 3
    padding = 1
    eps = 1e-3

    u = mx.random.normal((B, D, L))
    weights = mx.random.normal((D, K))
    bias = mx.random.normal((D,))

    def f(x):
        return mx.sum(conv1d_mlx(x, weights, bias, padding, is_bhl=True))

    # Analytical gradient
    grad_fn = mx.grad(f)
    du_analytical = grad_fn(u)

    # Numerical gradient (central differences)
    du_numerical = mx.zeros_like(u)
    for b in range(B):
        for d in range(D):
            for l in range(L):
                u_plus = mx.array(u)
                u_minus = mx.array(u)

                # Perturb
                u_plus_val = u_plus[b, d, l].item() + eps
                u_minus_val = u_minus[b, d, l].item() - eps

                # MLX arrays are immutable - need to reconstruct
                u_plus = u.at[b, d, l].add(eps)
                u_minus = u.at[b, d, l].add(-eps)

                # Finite difference
                f_plus = f(u_plus).item()
                f_minus = f(u_minus).item()
                du_numerical[b, d, l] = (f_plus - f_minus) / (2 * eps)

    # Compare
    max_diff = mx.max(mx.abs(du_analytical - du_numerical)).item()
    rel_error = max_diff / (mx.max(mx.abs(du_analytical)).item() + 1e-8)

    print(f"Max absolute difference: {max_diff}")
    print(f"Relative error: {rel_error}")

    assert rel_error < 1e-2, f"Gradient check failed: relative error {rel_error}"

    print("✓ Numerical gradient check passed")


if __name__ == "__main__":
    test_conv1d_forward_simple()
    test_conv1d_backward()
    test_conv1d_numerical_gradient()
    print("\n✓ All tests passed!")
