# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Block coarsening, refinement and feature transfer in integer voxel space."""

import math
import operator
from typing import Any

import warp as wp

from ._array import _box_coord, _check_strides, _in_box
from ._pooling import max_pool, mean_pool, window_pool
from .field import IndexMap, feature_row
from .grid import (
    Grid,
    _find,
    _local,
    _mask_counts,
    _masked_grid,
    _project,
    _shr,
    _slot_count,
    _unique_keys,
    build_blocks,
    build_from_voxels,
)
from .topology import active_voxels


def _axis_sizes(size, name, minimum):
    try:
        shape = (operator.index(size),) * 3
    except TypeError:
        try:
            shape = tuple(operator.index(n) for n in size)
        except TypeError as err:
            raise ValueError(f"{name} must be an integer or three integers") from err
    if len(shape) != 3 or any(n < minimum or n >= 2**31 for n in shape):
        raise ValueError(f"{name} needs three int32 components of at least {minimum}")
    return shape


def _uniform_shift(extent):
    n = extent[0]
    return n.bit_length() - 1 if extent == (n, n, n) and n & (n - 1) == 0 else -1


@wp.func
def _parent_coord(p: wp.vec3i, extent: wp.vec3i):
    return wp.vec3i(p[0] // extent[0], p[1] // extent[1], p[2] // extent[2])


@wp.func
def _parent_coord(p: wp.vec3i, shift: int):
    return _shr(p, shift)


@wp.kernel(enable_backward=False)
def _parents(points: wp.array[wp.vec3i], extent: wp.vec3i, out: wp.array[wp.vec3i]):
    i = wp.tid()
    out[i] = _parent_coord(points[i], extent)


def coarsen_grid(grid: Grid, factor: int | tuple = 2) -> Grid:
    """Activate one parent floor(p/factor) per active voxel p, preserving the input layout.

    Factor is a positive integer or an XYZ triple. For voxel-center world transforms,
    multiply each spacing by its factor and shift the origin by half the added width.
    """
    extent = _axis_sizes(factor, "factor", 1)
    bits = _uniform_shift(extent)
    if bits == 0:
        return grid
    layout = "tree" if grid.directory.tree else "hash"
    if bits > 0 and not len(grid.masks):
        # Coarsening a full leaf maps its 8³ voxels to a smaller aligned cube.
        points = grid.leaf_coords
        if bits < 3:
            return _small_children(points, 3 - bits, layout)
        bits -= 3
        if bits == 0:
            return build_from_voxels(points, layout)
    else:
        points = active_voxels(grid)
    parents = wp.empty_like(points)
    if len(points):
        if bits >= 0:
            wp.launch(_project, len(points), [points, bits, parents], device=points.device)
        else:
            wp.launch(_parents, len(points), [points, wp.vec3i(extent), parents], device=points.device)
    return build_from_voxels(parents, layout)


@wp.kernel(enable_backward=False)
def _check_parents(points: wp.array[wp.vec3i], low: wp.vec3i, high: wp.vec3i, invalid: wp.array[int]):
    p = points[wp.tid()]
    if not _in_box(p, low, high):
        wp.atomic_or(invalid, 0, 1)


@wp.kernel(enable_backward=False)
def _child_coords(points: wp.array[wp.vec3i], extent: wp.vec3i, volume: int, out: wp.array[wp.vec3i]):
    i = wp.tid()
    out[i] = _box_coord(wp.cw_mul(points[i // volume], extent), extent, i % volume)


@wp.kernel(enable_backward=False)
def _child_leaves(points: wp.array[wp.vec3i], bits: int, out: wp.array[wp.vec3i]):
    i = wp.tid()
    mask = (1 << bits) - 1
    offset = wp.vec3i((i >> (2 * bits)) & mask, (i >> bits) & mask, i & mask)
    out[i] = points[i >> (3 * bits)] * (1 << bits) + offset


@wp.kernel(enable_backward=False)
def _child_masks(
    points: wp.array[wp.vec3i],
    bits: int,
    leaves: wp.array[wp.vec3i],
    buckets: wp.array[int],
    masks: wp.array[wp.uint32],
):
    p = points[wp.tid()]
    factor = 1 << bits
    leaf = _find(leaves, buckets, _shr(p, 3 - bits))
    start = _local(p * factor, 3)
    # Each parent block fits inside one fine leaf. Set a z-contiguous run for each (x,y).
    run = (wp.uint32(1) << wp.uint32(factor)) - wp.uint32(1)
    for x in range(factor):
        for y in range(factor):
            slot = start + (x << 6) + (y << 3)
            wp.atomic_or(masks, 16 * leaf + (slot >> 5), run << wp.uint32(slot & 31))


def _small_children(points, bits, layout):
    """Assemble aligned 2³ or 4³ cubes, one per distinct parent coordinate."""
    device = points.device
    keys = wp.empty_like(points)
    if len(points):
        wp.launch(_project, len(points), [points, 3 - bits, keys], device=device)
    leaves, buckets = _unique_keys(keys)
    slots = _slot_count(leaves)
    if len(points) * (1 << (3 * bits)) == slots:
        return build_blocks(leaves, layout)
    words = slots // 32
    masks = wp.zeros(words, wp.uint32, device=device)
    wp.launch(_child_masks, len(points), [points, bits, leaves, buckets, masks], device=device)
    counts = wp.zeros(words + 1, int, device=device)
    wp.launch(_mask_counts, words, [masks, counts], device=device)
    return _masked_grid(leaves, masks, counts, layout)


def refine_grid(grid: Grid, factor: int | tuple = 2) -> Grid:
    """Activate every integer child in [factor*p, factor*p+factor-1] of each active parent.

    Factor is a positive integer or an XYZ triple. Use prune_topology first to select a subset of
    parents. The result retains the directory layout. The inverse transform of
    coarsen_grid gives its voxel-center spacing and origin.
    """
    extent = _axis_sizes(factor, "factor", 1)
    bits = _uniform_shift(extent)
    if bits == 0:
        return grid
    volume = math.prod(extent)
    if grid.active_count * volume > 2**31 - 1:
        raise ValueError("refined grid exceeds signed 32-bit voxel addressing")
    full = not len(grid.masks)
    points = grid.leaf_coords if full else active_voxels(grid)
    device = points.device
    layout = "tree" if grid.directory.tree else "hash"
    if not len(points):
        return build_blocks(points, layout)
    # All children fit when -floor(2**31/f) <= parent < floor(2**31/f) on each axis.
    lo = tuple(-(2**31 // k) for k in extent)
    hi = tuple(2**31 // k - 1 for k in extent)
    d = grid.directory
    if any(d.leaf_min[a] * 8 < lo[a] or d.leaf_max[a] * 8 + 7 > hi[a] for a in range(3)):
        if full:
            raise ValueError("refined coordinates exceed signed int32")
        # Empty slots at the limits do not constrain refinement.
        invalid = wp.zeros(1, dtype=int, device=device)
        wp.launch(_check_parents, len(points), [points, wp.vec3i(lo), wp.vec3i(hi), invalid], device=device)
        if invalid.numpy()[0]:
            raise ValueError("refined coordinates exceed signed int32")

    if full or bits < 0:
        children = wp.empty(len(points) * volume, wp.vec3i, device=device)
        wp.launch(_child_coords, len(children), [points, wp.vec3i(extent), volume, children], device=device)
        if full:
            # Integer refinement takes one full leaf to an aligned box of full leaves.
            return build_blocks(children, layout)
        return build_from_voxels(children, layout)

    factor = extent[0]
    if factor >= 8:
        leaves = points
        if factor > 8:
            leaves = wp.empty(len(points) * (factor // 8) ** 3, wp.vec3i, device=device)
            wp.launch(_child_leaves, len(leaves), [points, bits - 3, leaves], device=device)
        return build_blocks(leaves, layout)

    return _small_children(points, bits, layout)


def _check_features(source, values, destination):
    device = source.grid.leaf_coords.device
    if destination.leaf_coords.device != device:
        raise ValueError("grids must be on the same device")
    if (
        not isinstance(values, wp.array)
        or not (
            (values.ndim == 1 and values.dtype in (wp.float32, wp.vec2, wp.vec3, wp.vec4))
            or (values.ndim == 2 and values.dtype == wp.float32)
        )
        or len(values) < source.feature_count
        or values.device != device
    ):
        raise ValueError(
            "expected float32 feature rows or 1D vec2/vec3/vec4 values covering the index map on its device"
        )
    _check_strides(values.shape, values.dtype, values.strides)
    _check_strides((destination.active_count, *values.shape[1:]), values.dtype)


def pool_features(
    source: IndexMap,
    values: wp.array,
    coarse: Grid,
    factor: int | tuple = 2,
    *,
    stride: int | tuple = 0,
    reduction: str = "mean",
) -> wp.array:
    """Pool features into the compact ranks of a resident destination grid.

    A destination voxel p samples the integer box starting at p * stride with
    extent factor. Integers broadcast to all axes. Triples specify XYZ components.
    A stride component of zero uses that axis's factor. Only active destination
    voxels receive an output, including when their windows overlap.

    Mean pooling divides the sum of active fine samples by the full window
    volume. Max pooling selects the largest active value per channel, breaking
    ties by the first XYZ coordinate. A window with no eligible values returns
    zero for a mean or negative infinity for a maximum. NaN and negative
    infinity are ineligible for maxima. Both reductions differentiate shared
    feature rows and accumulate contributions from overlapping windows.

    Supply a 2D float32 array of (rows, channels) or a 1D float32/vec2/vec3/vec4
    array. The result preserves the input channel shape.
    """
    extent = _axis_sizes(factor, "factor", 1)
    step = tuple(s or n for s, n in zip(_axis_sizes(stride, "stride", 0), extent, strict=True))
    _check_features(source, values, coarse)
    if reduction not in ("mean", "max"):
        raise ValueError('reduction must be "mean" or "max"')
    bits = _uniform_shift(extent)
    if step != extent or bits < 0:
        return window_pool(source, values, coarse, extent, step, reduction)
    if reduction == "max":
        return max_pool(source, values, coarse, bits)
    return mean_pool(source, values, coarse, bits)


@wp.kernel
def _inject(source: IndexMap, values: wp.array[Any], coords: wp.array[wp.vec3i], factor: Any, out: wp.array[Any]):
    i = wp.tid()
    out[i] = values[feature_row(source, _parent_coord(coords[i], factor))]


@wp.kernel
def _inject_channels(
    source: IndexMap, values: wp.array2d[float], coords: wp.array[wp.vec3i], factor: Any, out: wp.array2d[float]
):
    i = wp.tid()
    row = feature_row(source, _parent_coord(coords[i], factor))
    for c in range(values.shape[1]):
        out[i, c] = values[row, c]


def inject_features(source: IndexMap, values: wp.array, destination: Grid, factor: int | tuple = 1) -> wp.array:
    """Copy a source row to each active destination voxel p using floor(p/factor).

    Factor one transfers between grids on the same lattice. A positive integer
    or XYZ triple prolongs coarse features onto fine voxels. Missing parents read the source's
    background row. Repeated rows accumulate gradients under Warp Tape. The input
    row format and channel count are preserved, as in pool_features.
    """
    extent = _axis_sizes(factor, "factor", 1)
    bits = _uniform_shift(extent)
    _check_features(source, values, destination)
    points = active_voxels(destination)
    out = wp.empty(
        (len(points), *values.shape[1:]), values.dtype, device=values.device, requires_grad=values.requires_grad
    )
    if out.size:
        wp.launch(
            _inject_channels if values.ndim == 2 else _inject,
            len(points),
            [source, values, points, bits if bits >= 0 else wp.vec3i(extent)],
            [out],
            device=values.device,
        )
    return out
