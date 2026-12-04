# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Face-connected components of an active voxel set."""

import warp as wp

from ._array import _scan_total
from .grid import Grid, _corner_address, rank_from_address, slot_coord


@wp.kernel(enable_backward=False)
def _init_runs(grid: Grid, parents: wp.array[int]):
    slot = wp.tid()
    i = rank_from_address(grid, slot)
    if i >= 0:
        # Consecutive active slots along z have consecutive compact ranks.
        parents[i] = wp.where((slot & 7) != 0 and rank_from_address(grid, slot - 1) >= 0, i - 1, i)


@wp.func
def _root(parents: wp.array[int], rank: int):
    i = rank
    parent = wp.atomic_add(parents, i, 0)
    while parent != i:
        grandparent = wp.atomic_add(parents, parent, 0)
        if grandparent != parent:
            wp.atomic_min(parents, i, grandparent)
        i = parent
        parent = grandparent
    return parent


@wp.func
def _join(parents: wp.array[int], first: int, second: int):
    a = _root(parents, first)
    b = _root(parents, second)
    while a != b:
        high = wp.max(a, b)
        low = wp.min(a, b)
        # Only a current root can be attached. Every successful link decreases the rank.
        previous = wp.atomic_cas(parents, high, high, low)
        if previous == high:
            break
        a = _root(parents, previous)
        b = _root(parents, low)


@wp.kernel(enable_backward=False)
def _connect(grid: Grid, parents: wp.array[int]):
    slot = wp.tid()
    i = rank_from_address(grid, slot)
    if i >= 0:
        p = slot_coord(grid.leaf_coords[slot >> 9], slot)
        previous_active = (slot & 7) != 0 and rank_from_address(grid, slot - 1) >= 0
        for axis in range(3):
            if axis != 2 or (slot & 7) == 7:
                d = wp.vec3i(0)
                d[axis] = 1
                neighbor = _corner_address(grid, p, slot, d)
                j = rank_from_address(grid, neighbor)
                if j >= 0:
                    # Adjacent z runs need just their first common face.
                    if axis == 2 or not previous_active or rank_from_address(grid, neighbor - 1) < 0:
                        _join(parents, i, j)


@wp.kernel(enable_backward=False)
def _mark_roots(parents: wp.array[int], counts: wp.array[int]):
    i = wp.tid()
    counts[i] = int(parents[i] == i)


@wp.kernel(enable_backward=False)
def _write_labels(parents: wp.array[int], offsets: wp.array[int], labels: wp.array[int]):
    i = wp.tid()
    root = i
    while parents[root] != root:
        root = parents[root]
    labels[i] = offsets[root]


def connected_components(grid: Grid) -> tuple[wp.array, int]:
    """Label the six-face-connected components of the active voxels.

    Returns an int32 array in compact active-rank order and the number of components.
    Labels range from zero through count minus one, ordered by the smallest active
    rank in each component. Use voxel_index to resolve a coordinate before looking
    up its label. Edge and corner contacts alone do not join components.
    """
    n = int(grid.active_count)
    device = grid.leaf_coords.device
    labels = wp.empty(n, int, device=device)
    if n == 0:
        return labels, 0
    parents = wp.empty_like(labels)
    counts = wp.zeros(n + 1, int, device=device)
    slots = len(grid.leaf_coords) * 512
    wp.launch(_init_runs, slots, [grid], [parents], device=device, record_tape=False)
    wp.launch(_connect, slots, [grid, parents], device=device, record_tape=False)
    wp.launch(_mark_roots, n, [parents], [counts], device=device, record_tape=False)
    offsets, count = _scan_total(counts)
    wp.launch(_write_labels, n, [parents, offsets], [labels], device=device, record_tape=False)
    return labels, count
