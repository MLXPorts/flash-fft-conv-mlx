"""
Depthwise 1D convolution backward pass - MLX Metal implementation.

Training-only, includes gradient kernels.
"""

import mlx.core as mx
import mlx.nn as nn

# Metal kernel header
_HEADER = """#include <metal_stdlib>
using namespace metal;
"""

# Backward kernel for input gradient
_SRC_BWD_INPUT = r"""
// params: [B, D, L, K, padding, L_out]
uint B = params[0];
uint D = params[1];
uint L = params[2];
uint K = params[3];
uint padding = params[4];
uint L_out = params[5];

uint tid = thread_position_in_grid.x;
uint total = B * D * L;
if (tid >= total) return;

// Decode indices for input positions
uint b = tid / (D * L);
uint rem = tid % (D * L);
uint d = rem / L;
uint l_in = rem % L;

float acc = 0.0f;

// For each position in input, accumulate gradients from outputs that used it
uint dout_base = b * D * L_out + d * L_out;
uint w_base = d * K;

for (uint k = 0; k < K; ++k) {
    // Output position that used this input at kernel position k
    int l_out = int(l_in) + int(padding) - int(k);
    if (l_out >= 0 && l_out < int(L_out)) {
        acc += dout[dout_base + uint(l_out)] * weights[w_base + k];
    }
}

du[tid] = acc;
"""

# Backward kernel for weight gradient
_SRC_BWD_WEIGHT = r"""
// params: [B, D, L, K, padding, L_out]
// Each thread computes one weight gradient dw[d, k]
uint B = params[0];
uint D = params[1];
uint L = params[2];
uint K = params[3];
uint padding = params[4];
uint L_out = params[5];

uint tid = thread_position_in_grid.x;
uint total = D * K;
if (tid >= total) return;

uint d = tid / K;
uint k = tid % K;

float acc = 0.0f;

// Accumulate across batch and sequence
for (uint b = 0; b < B; ++b) {
    uint u_base = b * D * L + d * L;
    uint dout_base = b * D * L_out + d * L_out;

    for (uint l_out = 0; l_out < L_out; ++l_out) {
        int l_in = int(l_out) - int(padding) + int(k);
        if (l_in >= 0 && l_in < int(L)) {
            acc += dout[dout_base + l_out] * u[u_base + uint(l_in)];
        }
    }
}

dw[tid] = acc;
"""

# Backward kernel for bias gradient
_SRC_BWD_BIAS = r"""
// params: [B, D, L_out]
// Each thread computes one bias gradient db[d]
uint B = params[0];
uint D = params[1];
uint L_out = params[2];

uint d = thread_position_in_grid.x;
if (d >= D) return;

float acc = 0.0f;

// Sum across batch and sequence
for (uint b = 0; b < B; ++b) {
    uint dout_base = b * D * L_out + d * L_out;
    for (uint l = 0; l < L_out; ++l) {
        acc += dout[dout_base + l];
    }
}

db[d] = acc;
"""

class Conv1dBackward(nn.Module):
    """
    Depthwise 1D convolution backward pass as nn.Module.

    Compiles Metal gradient kernels once at initialization and reuses them.
    """
    def __init__(self):
        super().__init__()

        # Compile gradient kernels once - stored as instance variables
        self.kernel_input = mx.fast.metal_kernel(
            name="conv1d_bwd_input",
            input_names=["params", "dout", "weights"],
            output_names=["du"],
            header=_HEADER,
            source=_SRC_BWD_INPUT
        )

        self.kernel_weight = mx.fast.metal_kernel(
            name="conv1d_bwd_weight",
            input_names=["params", "dout", "u"],
            output_names=["dw"],
            header=_HEADER,
            source=_SRC_BWD_WEIGHT
        )

        self.kernel_bias = mx.fast.metal_kernel(
            name="conv1d_bwd_bias",
            input_names=["params", "dout"],
            output_names=["db"],
            header=_HEADER,
            source=_SRC_BWD_BIAS
        )

    def __call__(self, dout, input, weight, bias, padding, is_bhl=True):
        """
        Depthwise 1D convolution backward pass.

        Matches monarch_cuda API: conv1d_backward(dout, input, weight, bias, padding, is_bhl)

        Args:
            dout: Gradient of output [B, D, L_out] or [B, L_out, D]
            input: Original input [B, D, L] or [B, L, D]
            weight: Original weights [D, K] or [K, D]
            bias: Original bias [D]
            padding: Padding amount (uint)
            is_bhl: Layout flag (bool)

        Returns:
            tuple: (du, dweight, dbias)
        """
        # Handle layout
        if not is_bhl:
            dout = dout.transpose(0, 2, 1)
            input = input.transpose(0, 2, 1)
            weight = weight.transpose(0, 1)

        # Use MLX scalars
        B = mx.array(input.shape[0], dtype=mx.uint32)
        D = mx.array(input.shape[1], dtype=mx.uint32)
        L = mx.array(input.shape[2], dtype=mx.uint32)
        K = mx.array(weight.shape[1], dtype=mx.uint32)
        L_out = mx.array(dout.shape[2], dtype=mx.uint32)
        padding_mx = mx.array(padding, dtype=mx.uint32)

        params = mx.stack([B, D, L, K, padding_mx, L_out])

        one = mx.array(1, dtype=mx.uint32)
        tpg_256 = mx.array(256, dtype=mx.uint32)

        # Gradient wrt input
        total_u = mx.multiply(mx.multiply(B, D), L)
        tg_u = mx.minimum(tpg_256, total_u)
        grid_u = (total_u, one, one)
        tg_u_tuple = (tg_u, one, one)

        du, = self.kernel_input(
            inputs=[params, dout.reshape(-1), weight.reshape(-1)],
            output_shapes=[(total_u,)],
            output_dtypes=[input.dtype],
            grid=grid_u,
            threadgroup=tg_u_tuple
        )
        # Reshape needs Python ints
        du = du.reshape(int(B.item()), int(D.item()), int(L.item()))

        # Gradient wrt weights
        total_w = mx.multiply(D, K)
        tg_w = mx.minimum(tpg_256, total_w)
        grid_w = (total_w, one, one)
        tg_w_tuple = (tg_w, one, one)

        dw, = self.kernel_weight(
            inputs=[params, dout.reshape(-1), input.reshape(-1)],
            output_shapes=[(total_w,)],
            output_dtypes=[weight.dtype],
            grid=grid_w,
            threadgroup=tg_w_tuple
        )
        # Reshape needs Python ints
        dw = dw.reshape(int(D.item()), int(K.item()))

        # Gradient wrt bias
        params_b = mx.stack([B, D, L_out])
        tg_b = mx.minimum(tpg_256, D)
        grid_b = (D, one, one)
        tg_b_tuple = (tg_b, one, one)

        db, = self.kernel_bias(
            inputs=[params_b, dout.reshape(-1)],
            output_shapes=[(D,)],
            output_dtypes=[bias.dtype],
            grid=grid_b,
            threadgroup=tg_b_tuple
        )

        # Handle layout
        if not is_bhl:
            du = du.transpose(0, 2, 1)
            dw = dw.transpose(0, 1)

        return du, dw, db


# Singleton instance
_CONV1D_BACKWARD = None

def conv1d_backward(dout, input, weight, bias, padding, is_bhl=True):
    """
    Depthwise 1D convolution backward pass (function API for backward compatibility).

    Matches monarch_cuda API: conv1d_backward(dout, input, weight, bias, padding, is_bhl)

    Args:
        dout: Gradient of output [B, D, L_out] or [B, L_out, D]
        input: Original input [B, D, L] or [B, L, D]
        weight: Original weights [D, K] or [K, D]
        bias: Original bias [D]
        padding: Padding amount (uint)
        is_bhl: Layout flag (bool)

    Returns:
        tuple: (du, dweight, dbias)
    """
    global _CONV1D_BACKWARD
    if _CONV1D_BACKWARD is None:
        _CONV1D_BACKWARD = Conv1dBackward()
    return _CONV1D_BACKWARD(dout, input, weight, bias, padding, is_bhl)
