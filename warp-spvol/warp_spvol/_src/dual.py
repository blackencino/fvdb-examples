# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Corner support and wireframes of active unit voxels."""

import warp as wp

from .active_morphology import _dilated_leaves, _row, _source_leaf
from .grid import Grid, _slot_count, rank_from_address, slot_coord
from .topology import _result


@wp.func
def _corner(k: int):
    return wp.vec3i(k >> 2, (k >> 1) & 1, k & 1)


@wp.kernel(enable_backward=False)
def _incident_leaves(grid: Grid, coords: wp.array[wp.vec3i], neighbors: wp.array2d[int]):
    leaf, k = wp.tid()
    neighbors[leaf, k] = _source_leaf(grid, coords[leaf] - _corner(k))


@wp.kernel(enable_backward=False)
def _dual_masks(grid: Grid, neighbors: wp.array2d[int], interior: bool, masks: wp.array[wp.uint32]):
    word = wp.tid()
    leaf = word >> 4
    packed = wp.uint32(0)
    for j in range(4):
        row = wp.where(interior, wp.uint32(255), wp.uint32(0))
        for k in range(4):
            x = ((word >> 1) & 7) - (k >> 1)
            y = (word & 1) * 4 + j - (k & 1)
            cell = 4 * int(x < 0) + 2 * int(y < 0)
            same = _row(grid, neighbors[leaf, cell], x, y)
            lower = _row(grid, neighbors[leaf, cell + 1], x, y)
            # At a z-leaf boundary, bit zero receives bit seven of the lower leaf.
            shifted = (same << wp.uint32(1)) | (lower >> wp.uint32(7))
            row = wp.where(interior, row & same & shifted, row | same | shifted)
        packed |= (row & wp.uint32(255)) << wp.uint32(j * 8)
    masks[word] = packed


def dual_grid(grid: Grid, *, exclude_border: bool = False) -> Grid:
    """Build the corner lattice of the active voxels in the input's directory layout.

    Voxel p contributes the eight integer corner labels p + {0, 1}^3. A label c
    denotes position c - 0.5 in input voxel coordinates. With exclude_border=True
    a corner is active only when all eight incident voxels are active. Labels
    outside the signed int32 lattice are clipped.

    Grid stores topology in index space. For a source with origin O and spacing
    h the output origin is O - h/2. Apply that shift on every call, including
    nested duals. Both border modes use the same corner labels.
    """
    leaves = grid.leaf_coords
    device = leaves.device
    if not grid.active_count:
        return _result(grid, wp.empty(0, wp.vec3i, device=device), wp.empty(0, wp.uint32, device=device))
    if not exclude_border:
        leaves = _dilated_leaves(grid, 3, positive_only=True)
        if not len(grid.masks):
            # A full source leaf and every emitted neighbor contain at least
            # one dual corner. The final dense slot count is already known.
            _slot_count(leaves)
    # At most eight candidates per source leaf, so masks and neighbor indices
    # fit signed array axes even when the final Grid's dense slot count would not.
    neighbors = wp.empty((len(leaves), 8), int, device=device)
    masks = wp.empty(len(leaves) * 16, wp.uint32, device=device)
    wp.launch(_incident_leaves, neighbors.shape, [grid, leaves, neighbors], device=device, record_tape=False)
    wp.launch(_dual_masks, len(masks), [grid, neighbors, exclude_border, masks], device=device, record_tape=False)
    return _result(grid, leaves, masks)


@wp.kernel(enable_backward=False)
def _edges(grid: Grid, vertices: wp.array[wp.vec3d], edges: wp.array[wp.vec2i]):
    i = wp.tid()
    rank = rank_from_address(grid, i)
    if rank < 0:
        return
    center = wp.vec3d(slot_coord(grid.leaf_coords[i >> 9], i))
    first = 8 * rank
    edge = 12 * rank
    for corner in range(wp.static(8)):
        vertices[first + corner] = center + wp.vec3d(_corner(corner)) - wp.vec3d(wp.float64(0.5))
        # Emit each undirected edge once within this voxel, in positive axis order.
        for k in range(wp.static(3)):
            step = 1 << k
            if (corner & step) == 0:
                edges[edge] = wp.vec2i(first + corner, first + corner + step)
                edge += 1


def edge_network(grid: Grid) -> tuple[wp.array, wp.array]:
    """Return the wireframe vertices (vec3d) and line segments (vec2i) of active voxels.

    Each input rank owns eight vertices in binary xyz corner order (z fastest)
    and twelve undirected edges indexing those vertices. Adjacent voxels retain
    their own copies of shared geometry, so a voxel attribute can color each
    wireframe independently. Positions are in input voxel coordinates. Float64
    preserves the half-voxel offsets over the full signed int32 lattice.
    """
    n = grid.active_count
    if n > (2**31 - 1) // 12:
        raise ValueError("wireframe output exceeds signed 32-bit array dimensions")
    device = grid.leaf_coords.device
    vertices = wp.empty(8 * n, wp.vec3d, device=device)
    edges = wp.empty(12 * n, wp.vec2i, device=device)
    if n:
        wp.launch(_edges, _slot_count(grid.leaf_coords), [grid, vertices, edges], device=device, record_tape=False)
    return vertices, edges
