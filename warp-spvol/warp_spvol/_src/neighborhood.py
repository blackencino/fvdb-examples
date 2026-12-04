# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Rank neighborhoods centered on arbitrary lattice coordinates or on the active grid."""

import math
import operator

import warp as wp

from ._array import _check_voxel_coords
from .grid import Grid, rank_from_address, slot_coord, voxel_index


@wp.kernel(enable_backward=False)
def _neighbors(grid: Grid, centers: wp.array[wp.vec3i], extent: wp.vec3i, stride: int, neighbors: wp.array2d[int]):
    i, k = wp.tid()
    row = i
    p = wp.vec3i()
    if centers.shape[0]:
        p = centers[i]
    else:
        row = rank_from_address(grid, i)
        if row < 0:
            return
        p = slot_coord(grid.leaf_coords[i >> 9], i)
    offset = wp.vec3i(k / (extent[1] * extent[2]), (k / extent[2]) % extent[1], k % extent[2])
    q = wp.vec3l(p) * wp.int64(stride) + wp.vec3l(offset - (extent - wp.vec3i(1)) / 2)
    rank = int(-1)
    if wp.min(q) >= wp.int64(-2147483648) and wp.max(q) <= wp.int64(2147483647):
        rank = voxel_index(grid, wp.vec3i(q))
    neighbors[row, k] = rank


def neighbor_ranks(grid: Grid, centers: wp.array | None = None, kernel_size=3, *, stride: int = 1) -> wp.array:
    """Gather compact ranks in a rectangular neighborhood of each supplied voxel coordinate.

    Each result row lists the sampled ranks in z-fastest order. For local kernel
    coordinate t, query stride * center + t - floor((kernel_size - 1) / 2).
    A missing neighbor or a sample outside the int32 lattice has rank -1.
    Centers can be inactive, repeated or strided. Omit centers for one row per
    active rank. Kernel size is an integer or three positive XYZ extents.
    """
    try:
        n = operator.index(kernel_size)
    except TypeError:
        try:
            shape = tuple(operator.index(v) for v in kernel_size)
        except TypeError as error:
            raise ValueError("kernel_size must be an integer or three integer extents") from error
    else:
        shape = (n, n, n)
    volume = math.prod(shape)
    if len(shape) != 3 or min(shape) < 1 or volume > (2**31 - 1) // 4:
        raise ValueError("kernel_size must have three positive extents with an int32-addressable stencil row")
    stride = operator.index(stride)
    if not 1 <= stride < 2**31:
        raise ValueError("stride must be a positive int32")
    device = grid.leaf_coords.device
    if centers is None:
        rows, threads = grid.active_count, len(grid.leaf_coords) * 512
    else:
        _check_voxel_coords(centers, device, "centers")
        rows = threads = len(centers)
    neighbors = wp.empty((rows, volume), wp.int32, device=device)
    if rows:
        wp.launch(
            _neighbors,
            (threads, volume),
            [grid, centers, wp.vec3i(*shape), stride],
            [neighbors],
            device=device,
            record_tape=False,
        )
    return neighbors
