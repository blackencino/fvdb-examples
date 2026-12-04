# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Learned cross-correlation at active voxels with reusable integer neighborhoods."""

import warp as wp

from warp_spvol._src._convolution_tile import cross_correlate_tiled
from warp_spvol._src.grid import Grid
from warp_spvol._src.neighborhood import neighbor_ranks

from ._array import _check_strides


def convolution_stencil(grid: Grid, kernel_size=3) -> wp.array:
    """Build the (active_count, K) compact input ranks for a stride-one submanifold convolution.

    An integer kernel size applies on every axis. A triple specifies independent
    XYZ extents. K is their product in z-fastest order. For kernel coordinate t
    and output voxel p, the entry is voxel_index(p + t - floor((size - 1) / 2)).
    Missing neighbors have rank -1. This ordinary int32 array can be reused
    across layers and channel counts while the topology remains fixed.
    """
    return neighbor_ranks(grid, kernel_size=kernel_size)


@wp.kernel
def _cross_correlate(
    neighbors: wp.array2d[int],
    features: wp.array2d[float],
    weights: wp.array3d[float],
    bias: wp.array[float],
    has_bias: bool,
    out: wp.array2d[float],
):
    i, c = wp.tid()
    value = float(0.0)
    if has_bias:
        value = bias[c]
    for k in range(neighbors.shape[1]):
        j = neighbors[i, k]
        if wp.uint32(j) < wp.uint32(features.shape[0]):
            for a in range(features.shape[1]):
                value += features[j, a] * weights[k, a, c]
    out[i, c] = value


def sparse_convolution(
    stencil: wp.array, features: wp.array, weights: wp.array, *, bias: wp.array | None = None
) -> wp.array:
    """Apply learned stride-one cross-correlation on the same active input and output voxels.

    Given `stencil` from `convolution_stencil`, `features` has float32 shape
    (active_count, Cin), and `weights` has float32 shape (K, Cin, Cout).
    For every output rank, sum features[j] @ weights[k] over its valid
    stencil entries. Missing neighbors contribute nothing. An optional
    float32 bias of length Cout is added per output. The (active_count,
    Cout) result supports Tape derivatives for features, weights and bias.
    """
    if not isinstance(stencil, wp.array) or stencil.dtype != wp.int32 or stencil.ndim != 2:
        raise ValueError("stencil must be a 2D int32 array of neighbor ranks")
    device = stencil.device
    if (
        not isinstance(features, wp.array)
        or features.dtype != wp.float32
        or features.ndim != 2
        or features.shape[0] != stencil.shape[0]
    ):
        raise ValueError("features must be float32 with one row per stencil row")
    if (
        not isinstance(weights, wp.array)
        or weights.dtype != wp.float32
        or weights.ndim != 3
        or weights.shape[:2] != (stencil.shape[1], features.shape[1])
    ):
        raise ValueError("weights must be float32 with shape (kernel_volume, input_channels, output_channels)")
    channels = weights.shape[2]
    if bias is not None and (not isinstance(bias, wp.array) or bias.dtype != wp.float32 or bias.shape != (channels,)):
        raise ValueError("bias must be float32 with one value per output channel")
    arrays = (features, weights) if bias is None else (features, weights, bias)
    if any(a.device != device for a in arrays):
        raise ValueError("stencil, features and weights must be on the same device")
    shape = (stencil.shape[0], channels)
    for a in (stencil, *arrays):
        _check_strides(a.shape, a.dtype, a.strides)
    _check_strides(shape, wp.float32)
    out = wp.empty(shape, float, device=device, requires_grad=any(a.requires_grad for a in arrays))
    if out.size and device.is_cuda and out.requires_grad and min(features.shape[1], channels) >= 16:
        wp.launch_tiled(
            cross_correlate_tiled,
            dim=((out.shape[0] + 15) // 16, (channels + 15) // 16),
            inputs=[stencil, features, weights, bias, bias is not None],
            outputs=[out],
            block_dim=32,
            device=device,
        )
    elif out.size:
        wp.launch(
            _cross_correlate, out.shape, [stencil, features, weights, bias, bias is not None], [out], device=device
        )
    return out
