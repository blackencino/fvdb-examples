# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Containment and intersection of axis-aligned boxes with active voxel cells."""

import math
import numbers
from typing import Any

import warp as wp

from ._array import _box_coord, _check_strides
from .grid import Grid, _round_voxel_component, _shr, find_leaf, voxel_index


@wp.func
def _leaf_matches(grid: Grid, leaf: int, tile: wp.vec3i, lo: wp.vec3i, hi: wp.vec3i, require_all: bool):
    if leaf < 0:
        return False
    if grid.masks.shape[0] == 0:
        return True
    origin = tile * 8
    first = wp.max(lo, origin) - origin
    last = wp.min(hi, origin + wp.vec3i(7)) - origin
    # A row of eight z samples lies within a single 32-bit activity word.
    zmask = ((wp.uint32(1) << wp.uint32(last[2] - first[2] + 1)) - wp.uint32(1)) << wp.uint32(first[2])
    for x in range(first[0], last[0] + 1):
        for y in range(first[1], last[1] + 1):
            mask = zmask << wp.uint32((y & 3) * 8)
            bits = grid.masks[leaf * 16 + x * 2 + (y >> 2)] & mask
            if require_all and bits != mask:
                return False
            if not require_all and bits != wp.uint32(0):
                return True
    return require_all


@wp.func
def _box_matches(grid: Grid, center: wp.vec3d, lower: wp.vec3d, upper: wp.vec3d, require_all: bool):
    if grid.active_count == 0 or not wp.isfinite(center):
        return False
    first = grid.directory.leaf_min * 8
    last = grid.directory.leaf_max * 8 + wp.vec3i(7)
    lo = wp.vec3i()
    hi = wp.vec3i()
    for axis in range(wp.static(3)):
        a = _round_voxel_component(center[axis] + lower[axis])
        b = _round_voxel_component(center[axis] + upper[axis])
        min_bound = wp.float64(first[axis])
        max_bound = wp.float64(last[axis])
        if b < min_bound or a > max_bound:
            return False
        if require_all and (a < min_bound or b > max_bound):
            return False
        # The bounds here also clip any-intersection queries to the int32 lattice.
        lo[axis] = int(wp.max(a, min_bound))
        hi[axis] = int(wp.min(b, max_bound))

    if lo == hi:
        return voxel_index(grid, lo) >= 0
    if not require_all and lo == first and hi == last:
        return True

    tile_lo = _shr(lo, 3)
    tile_hi = _shr(hi, 3)
    shape = tile_hi - tile_lo + wp.vec3i(1)
    leaves = grid.leaf_coords.shape[0]
    # The box may span 2**87 leaf coordinates. This comparison uses two
    # dimensions at most and never forms the product of all three.
    if wp.int64(shape[0]) * wp.int64(shape[1]) > wp.int64(leaves // shape[2]):
        if require_all:
            return False
        # A wide sparse query is bounded by the number of allocated leaves.
        for leaf in range(leaves):
            tile = grid.leaf_coords[leaf]
            if wp.min(tile - tile_lo) >= 0 and wp.min(tile_hi - tile) >= 0:
                if _leaf_matches(grid, leaf, tile, lo, hi, False):
                    return True
    else:
        for i in range(shape[0] * shape[1] * shape[2]):
            tile = _box_coord(tile_lo, shape, i)
            match = _leaf_matches(grid, find_leaf(grid.directory, tile * 8), tile, lo, hi, require_all)
            if match != require_all:
                return match
    return require_all


@wp.kernel(enable_backward=False)
def _query(
    grid: Grid, centers: wp.array[Any], lower: wp.vec3d, upper: wp.vec3d, require_all: bool, out: wp.array[bool]
):
    i = wp.tid()
    out[i] = _box_matches(grid, wp.vec3d(centers[i]), lower, upper, require_all)


def _offset(value):
    offsets = (float(value),) * 3 if isinstance(value, numbers.Real) else tuple(float(x) for x in value)
    if len(offsets) != 3 or not all(math.isfinite(x) for x in offsets):
        raise ValueError("box offsets must be finite scalars or three finite components")
    return offsets


def query_boxes(grid: Grid, centers: wp.array, lower=0.0, upper=0.0, *, mode: str = "any") -> wp.array:
    """Test axis-aligned boxes for intersection or containment in active voxel cells.

    Supply a 1D vec3f, vec3d or vec3i array of centers in voxel coordinates.
    Lower and upper offsets in voxel units may each be a scalar or three
    components, shared by all centers. Both endpoints are included. Offset
    points on a half-voxel face belong to the higher-index voxel, so a box of
    zero width samples exactly one cell. Endpoints use float64 arithmetic and
    retain representable neighbors of half-integer faces. Callers with world
    coordinates transform them to the grid lattice.

    The returned bool array has one entry per center. Mode "any" tests for
    at least one active cell and "all" requires every touched cell to be active.
    Space outside the signed int32 lattice is inactive. Nonfinite centers miss.
    """
    if mode not in ("any", "all"):
        raise ValueError("mode must be 'any' or 'all'")
    lower, upper = _offset(lower), _offset(upper)
    if any(a > b for a, b in zip(lower, upper, strict=True)):
        raise ValueError("lower offsets must not exceed upper offsets")
    device = grid.leaf_coords.device
    if (
        not isinstance(centers, wp.array)
        or centers.ndim != 1
        or centers.dtype not in (wp.vec3, wp.vec3d, wp.vec3i)
        or centers.device != device
    ):
        raise ValueError("centers must be a 1D vec3f, vec3d or vec3i array on the grid device")
    _check_strides(centers.shape, centers.dtype, centers.strides)
    result = wp.empty(len(centers), bool, device=device)
    if len(centers):
        wp.launch(
            _query,
            len(centers),
            [grid, centers, wp.vec3d(*lower), wp.vec3d(*upper), mode == "all", result],
            device=device,
            record_tape=False,
        )
    return result
