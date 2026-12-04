# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""The carved solid shared by the pose and depth-image fitting examples."""

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _solid(grid: sv.Grid, samples: wp.array[float]):
    i = wp.tid()
    p = wp.vec3(sv.slot_coord(grid.leaf_coords[i >> 9], i))
    lobes = sv.sdf_union(wp.length(p) - 4.9, wp.length(p - wp.vec3(3.5, 0.2, 0.7)) - 3.2)
    samples[i] = sv.sdf_difference(lobes, wp.length(p - wp.vec3(-2.5, 1.0, 2.0)) - 2.6)


def carved_solid(device, layout):
    leaves = np.indices((2, 2, 2), dtype=np.int32).reshape(3, -1).T - 1
    grid = sv.build_blocks(wp.array(leaves, wp.vec3i, device=device), layout)
    phi = wp.empty(grid.active_count, float, device=device)
    wp.launch(_solid, len(phi), [grid], [phi], device=device)
    return sv.value_field(grid, phi, 8)
