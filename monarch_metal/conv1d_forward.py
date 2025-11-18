"""
Depthwise 1D convolution forward pass - MLX Metal implementation.

Faithful translation of csrc/flashfftconv/conv1d/conv1d_bhl.cu
Includes CUDA optimizations: tiling (TILE_SIZE_L=4), K=3 fast path.
"""

import mlx.core as mx
import mlx.nn as nn

# Metal kernel header
_HEADER = """#include <metal_stdlib>
using namespace metal;
"""

# Forward kernel with tiling - matches CUDA implementation
_SRC_FWD_BHL = r"""
// CUDA: BX=256, TILE_SIZE_L=4
// params: [B, D, L, K, padding, L_out]
const uint TILE_SIZE_L = 4;

uint B = params[0];
uint D = params[1];
uint L = params[2];
uint K = params[3];
uint padding = params[4];
uint L_out = params[5];

// Thread indices (mimics CUDA blockIdx/threadIdx)
uint thread_id = thread_position_in_grid.x;
uint threads_per_group = threads_per_threadgroup.x;
uint group_id = thread_position_in_threadgroup.x;

// Map to batch/channel/position like CUDA
// CUDA: b = blockIdx.z, d = blockIdx.y * blockDim.y + threadIdx.y
//       l_offset = blockIdx.x * blockDim.x * TILE_SIZE_L + threadIdx.x
uint b = thread_id / (threads_per_group * D);
uint rem = thread_id % (threads_per_group * D);
uint d = rem / threads_per_group;
uint l_offset = (rem % threads_per_group);

if (b >= B || d >= D) return;

// Each thread processes TILE_SIZE_L output positions
for (uint l_tile = 0; l_tile < TILE_SIZE_L; ++l_tile) {
    uint l = l_offset + l_tile * threads_per_group;
    if (l >= L_out) continue;

    float acc = bias[d];

    // Depthwise conv: each channel has its own kernel
    uint u_base = b * D * L + d * L;
    uint w_base = d * K;

    // Optimized path for K=3 (common case)
    if (K == 3) {
        int idx = int(l) - int(padding);
        if (idx >= 0 && idx < int(L)) {
            acc = fma(u[u_base + uint(idx)], weights[w_base + 0], acc);
        }
        idx++;
        if (idx >= 0 && idx < int(L)) {
            acc = fma(u[u_base + uint(idx)], weights[w_base + 1], acc);
        }
        idx++;
        if (idx >= 0 && idx < int(L)) {
            acc = fma(u[u_base + uint(idx)], weights[w_base + 2], acc);
        }
    } else {
        // General case
        for (uint k = 0; k < K; ++k) {
            int idx = int(l) - int(padding) + int(k);
            if (idx >= 0 && idx < int(L)) {
                acc = fma(u[u_base + uint(idx)], weights[w_base + k], acc);
            }
        }
    }

    uint out_idx = b * D * L_out + d * L_out + l;
    out[out_idx] = acc;
}
"""

class Conv1dForward(nn.Module):
    """
    Depthwise 1D convolution forward pass as nn.Module.

    Compiles Metal kernel once at initialization and reuses it.
    """
    def __init__(self):
        super().__init__()

        # Compile kernel once - stored as instance variable
        self.kernel = mx.fast.metal_kernel(
            name="conv1d_fwd_bhl",
            input_names=["params", "u", "weights", "bias"],
            output_names=["out"],
            header=_HEADER,
            source=_SRC_FWD_BHL
        )

    def __call__(self, u, weight, bias, padding, is_bhl=True):
        """
        Depthwise 1D convolution forward pass.

        Matches monarch_cuda API: conv1d_forward(u, weight, bias, padding, is_bhl)

        Args:
            u: Input [B, D, L] for BHL or [B, L, D] for BLH
            weight: Weights [D, K] for BHL or [K, D] for BLH
            bias: Bias [D]
            padding: Padding amount (uint)
            is_bhl: Layout flag (bool)

        Returns:
            output: [B, D, L_out] for BHL or [B, L_out, D] for BLH
        """
        # Handle layout
        if not is_bhl:
            u = u.transpose(0, 2, 1)
            weight = weight.transpose(0, 1)

        # Use MLX scalars for all dimensions
        B = mx.array(u.shape[0], dtype=mx.uint32)
        D = mx.array(u.shape[1], dtype=mx.uint32)
        L = mx.array(u.shape[2], dtype=mx.uint32)
        K = mx.array(weight.shape[1], dtype=mx.uint32)
        padding_mx = mx.array(padding, dtype=mx.uint32)

        # Match CUDA: l_out = (l + 2 * padding - k + 1)
        two = mx.array(2, dtype=mx.uint32)
        one = mx.array(1, dtype=mx.uint32)
        L_out = mx.add(mx.subtract(mx.add(L, mx.multiply(two, padding_mx)), K), one)

        params = mx.stack([B, D, L, K, padding_mx, L_out])

        # Grid sizing to match CUDA tiling
        # CUDA: BX=256, TILE_SIZE_L=4
        threads_per_group = mx.array(256, dtype=mx.uint32)
        total_threads = mx.multiply(mx.multiply(B, D), threads_per_group)

        # MLX scalars work directly in tuples
        grid = (total_threads, one, one)
        threadgroup = (threads_per_group, one, one)

        # Calculate output size for kernel
        out_size = mx.multiply(mx.multiply(B, D), L_out)

        out, = self.kernel(
            inputs=[params, u.reshape(-1), weight.reshape(-1), bias],
            output_shapes=[(out_size,)],
            output_dtypes=[u.dtype],
            grid=grid,
            threadgroup=threadgroup
        )

        # Reshape needs Python ints
        out = out.reshape(int(B.item()), int(D.item()), int(L_out.item()))

        if not is_bhl:
            out = out.transpose(0, 2, 1)

        return out


# Singleton instance
_CONV1D_FORWARD = None

def conv1d_forward(u, weight, bias, padding, is_bhl=True):
    """
    Depthwise 1D convolution forward pass (function API for backward compatibility).

    Matches monarch_cuda API: conv1d_forward(u, weight, bias, padding, is_bhl)

    Args:
        u: Input [B, D, L] for BHL or [B, L, D] for BLH
        weight: Weights [D, K] for BHL or [K, D] for BLH
        bias: Bias [D]
        padding: Padding amount (uint)
        is_bhl: Layout flag (bool)

    Returns:
        output: [B, D, L_out] for BHL or [B, L_out, D] for BLH
    """
    global _CONV1D_FORWARD
    if _CONV1D_FORWARD is None:
        _CONV1D_FORWARD = Conv1dForward()
    return _CONV1D_FORWARD(u, weight, bias, padding, is_bhl)
