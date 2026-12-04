# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Set operations on active voxels in a single integer lattice."""

import math
import operator
from typing import Any

import warp as wp

from warp_spvol._src.grid import (
    Grid,
    _box_leaves,
    _mask_counts,
    _masked_grid,
    _slot_count,
    build_blocks,
    find_leaf,
    slot_coord,
    voxel_index,
)

from ._array import _box_coord, _check_strides, _check_voxel_coords, _scan_total


@wp.kernel(enable_backward=False)
def _last_sample(grid: Grid, voxels: wp.array[wp.vec3i], source: wp.array[int]):
    i = wp.tid()
    rank = voxel_index(grid, voxels[i])
    if rank >= 0:
        wp.atomic_max(source, rank, i)


def _voxel_source_indices(grid, voxels):
    device = grid.leaf_coords.device
    source = wp.full(int(grid.active_count), -1, dtype=int, device=device)
    if len(source) and len(voxels):
        wp.launch(_last_sample, len(voxels), [grid, voxels, source], device=device, record_tape=False)
    return source


def voxel_source_indices(grid: Grid, voxels: wp.array) -> wp.array:
    """Map each active rank to its last occurrence in a coordinate array, or -1 if absent.

    The returned int32 indices can be reused to transfer several arrays attached to the
    same coordinates. Duplicate source coordinates always select the largest input index.
    """
    _check_voxel_coords(voxels, grid.leaf_coords.device, "voxels")
    return _voxel_source_indices(grid, voxels)


@wp.func
def _word(grid: Grid, leaf: int, word: int) -> wp.uint32:
    if leaf < 0:
        return wp.uint32(0)
    if grid.masks.shape[0] == 0:
        return ~wp.uint32(0)
    return grid.masks[leaf * 16 + word]


@wp.func
def _write_active(grid: Grid, rank: int, slot: int, out: wp.array[wp.vec3i]):
    out[rank] = slot_coord(grid.leaf_coords[slot >> 9], slot)


@wp.func
def _write_active(grid: Grid, rank: int, slot: int, out: wp.array[int]):
    out[rank] = slot


@wp.kernel(enable_backward=False)
def _dense_active(grid: Grid, out: wp.array[Any]):
    i = wp.tid()
    _write_active(grid, i, i, out)


@wp.kernel(enable_backward=False)
def _masked_active(grid: Grid, out: wp.array[Any]):
    word = wp.tid()
    mask = grid.masks[word]
    rank = grid.bases[word]
    while mask != wp.uint32(0):
        first = mask & (~mask + wp.uint32(1))
        _write_active(grid, rank, word * 32 + wp.bit_count(first - wp.uint32(1)), out)
        rank += 1
        mask ^= first


def _active_array(grid, dtype):
    device = grid.leaf_coords.device
    out = wp.empty(grid.active_count, dtype=dtype, device=device)
    if len(out):
        masked = bool(len(grid.masks))
        wp.launch(
            _masked_active if masked else _dense_active,
            len(grid.masks) if masked else len(out),
            [grid, out],
            device=device,
            record_tape=False,
        )
    return out


def active_voxels(grid: Grid) -> wp.array:
    """Return integer voxel coordinates in compact rank order on the grid device.

    For each returned coordinate p at index i, voxel_index(grid, p) equals i.
    """
    return _active_array(grid, wp.vec3i)


def active_addresses(grid: Grid) -> wp.array:
    """Return the int32 leaf-slot address of every active rank on the grid device.

    Use these addresses to index dense block payloads or to reuse an inverse
    map across kernels. The table stays valid while the topology is fixed.
    """
    return _active_array(grid, wp.int32)


@wp.kernel(enable_backward=False)
def _init_bounds(grid: Grid, bounds: wp.array[wp.vec3i]):
    lower = grid.directory.leaf_min * 8
    upper = grid.directory.leaf_max * 8 + wp.vec3i(7)
    if grid.masks.shape[0]:
        # Reverse the allocated extrema to seed the min/max reduction.
        bounds[0] = upper
        bounds[1] = lower
    else:
        bounds[0] = lower
        bounds[1] = upper


@wp.kernel(enable_backward=False)
def _masked_bounds(grid: Grid, bounds: wp.array[wp.vec3i]):
    leaf = wp.tid()
    lower = wp.vec3i(7)
    upper = wp.vec3i(0)
    z_mask = wp.uint32(0)
    for word in range(16):
        bits = grid.masks[16 * leaf + word]
        if bits != wp.uint32(0):
            x = word >> 1
            lower[0] = wp.min(lower[0], x)
            upper[0] = wp.max(upper[0], x)
            # Four consecutive y rows share a word; each byte holds its eight z bits.
            for row in range(wp.static(4)):
                zs = (bits >> wp.uint32(8 * row)) & wp.uint32(255)
                if zs != wp.uint32(0):
                    y = 4 * (word & 1) + row
                    lower[1] = wp.min(lower[1], y)
                    upper[1] = wp.max(upper[1], y)
                    z_mask |= zs
    if z_mask != wp.uint32(0):
        for z in range(wp.static(8)):
            if (z_mask & (wp.uint32(1) << wp.uint32(z))) != wp.uint32(0):
                lower[2] = wp.min(lower[2], z)
                upper[2] = wp.max(upper[2], z)
        origin = grid.leaf_coords[leaf] * 8
        wp.atomic_min(bounds, 0, origin + lower)
        wp.atomic_max(bounds, 1, origin + upper)


def active_bounds(grid: Grid) -> wp.array:
    """Return the inclusive minimum and maximum active voxel coordinates on the grid device.

    The result contains two vec3i values. An empty grid returns two zero vectors;
    use grid.active_count to distinguish it from a grid active only at the origin.
    Full blocks use the allocated directory bounds. Masked grids reduce the packed
    activity words and ignore entirely inactive allocated leaves.
    """
    device = grid.leaf_coords.device
    if not grid.active_count:
        return wp.zeros(2, wp.vec3i, device=device)
    bounds = wp.empty(2, wp.vec3i, device=device)
    wp.launch(_init_bounds, 1, [grid, bounds], device=device, record_tape=False)
    if len(grid.masks):
        wp.launch(_masked_bounds, len(grid.leaf_coords), [grid, bounds], device=device, record_tape=False)
    return bounds


def _set_operation(operation):
    try:
        return {"union": 0, "intersection": 1, "difference": 2}[operation]
    except (KeyError, TypeError) as error:
        raise ValueError("operation must be 'union', 'intersection', or 'difference'") from error


@wp.func
def _combine_bits(x: wp.uint32, y: wp.uint32, op: int):
    if op == 0:
        return x | y
    if op == 1:
        return x & y
    return x & ~y


@wp.kernel
def _combine(a: Grid, b: Grid, op: int, coords: wp.array[wp.vec3i], masks: wp.array[wp.uint32]):
    i = wp.tid()
    left = int(-1)
    right = int(-1)
    if i < a.leaf_coords.shape[0]:
        p = a.leaf_coords[i]
        coords[i] = p
        left = i
        right = find_leaf(b.directory, p * 8)
    else:
        # Only union visits B's leaves. Shared leaves have already been combined in A's order.
        other = i - a.leaf_coords.shape[0]
        p = b.leaf_coords[other]
        coords[i] = p
        if find_leaf(a.directory, p * 8) < 0:
            right = other
    for j in range(16):
        x, y = _word(a, left, j), _word(b, right, j)
        masks[16 * i + j] = _combine_bits(x, y, op)


@wp.kernel
def _nonempty(masks: wp.array[wp.uint32], flags: wp.array[int]):
    i = wp.tid()
    bits = wp.uint32(0)
    for j in range(16):
        bits |= masks[16 * i + j]
    flags[i] = int(bits != wp.uint32(0))


@wp.kernel
def _compact_leaves(
    coords: wp.array[wp.vec3i],
    masks: wp.array[wp.uint32],
    offsets: wp.array[int],
    out: wp.array[wp.vec3i],
    out_masks: wp.array[wp.uint32],
):
    i = wp.tid()
    dst = offsets[i]
    if dst != offsets[i + 1]:
        out[dst] = coords[i]
        for j in range(16):
            out_masks[16 * dst + j] = masks[16 * i + j]


def _result(grid, coords, masks):
    """Drop empty leaves and rebuild ranks. Coords may temporarily exceed a grid's leaf count."""
    device = coords.device
    layout = "tree" if grid.directory.tree else "hash"
    if len(coords):
        flags = wp.zeros(len(coords) + 1, dtype=int, device=device)
        wp.launch(_nonempty, len(coords), [masks, flags], device=device)
        offsets, n = _scan_total(flags)
        if n != len(coords):
            kept = wp.empty(n, dtype=wp.vec3i, device=device)
            compact = wp.empty(16 * n, dtype=wp.uint32, device=device)
            if n:
                wp.launch(_compact_leaves, len(coords), [coords, masks, offsets, kept, compact], device=device)
            coords, masks = kept, compact
    if not len(coords):
        return build_blocks(coords, layout)
    _slot_count(coords)
    counts = wp.zeros(len(masks) + 1, dtype=int, device=device)
    wp.launch(_mask_counts, len(masks), [masks, counts], device=device)
    return _masked_grid(coords, masks, counts, layout)


def combine_topology(a: Grid, b: Grid, operation: str) -> Grid:
    """Return the union, intersection or difference of two active voxel sets.

    Both inputs use the same index space and device. The output inherits A's layout
    and omits empty leaves. Surviving A leaves retain their order. A union appends
    additional B leaves in their original order. Difference computes A minus B.
    """
    op = _set_operation(operation)
    device = a.leaf_coords.device
    if b.leaf_coords.device != device:
        raise ValueError("grids must be on the same device")
    n = len(a.leaf_coords) + (len(b.leaf_coords) if operation == "union" else 0)
    coords = wp.empty(n, dtype=wp.vec3i, device=device)
    masks = wp.empty(16 * n, dtype=wp.uint32, device=device)
    if n:
        wp.launch(_combine, n, [a, b, op, coords, masks], device=device)
    return _result(a, coords, masks)


@wp.kernel
def _prune(grid: Grid, keep: wp.array[bool], masks: wp.array[wp.uint32]):
    word = wp.tid()
    bits = _word(grid, word >> 4, word & 15)
    rank = 32 * word
    if grid.masks.shape[0]:
        rank = grid.bases[word]
    selected = wp.uint32(0)
    while bits != wp.uint32(0):
        first = bits & (~bits + wp.uint32(1))
        if keep[rank]:
            selected |= first
        rank += 1
        bits ^= first
    masks[word] = selected


def prune_topology(grid: Grid, keep: wp.array) -> Grid:
    """Keep active voxels selected by a bool array indexed by the input's compact ranks.

    The result omits empty leaves and preserves the relative order of the selected ranks.
    """
    device = grid.leaf_coords.device
    if not isinstance(keep, wp.array) or keep.dtype != wp.bool or keep.shape != (grid.active_count,):
        raise ValueError("keep must be a one-dimensional bool array with one entry per active voxel")
    if keep.device != device:
        raise ValueError("keep must be on the grid device")
    masks = wp.empty(16 * len(grid.leaf_coords), dtype=wp.uint32, device=device)
    if len(masks):
        wp.launch(_prune, len(masks), [grid, keep, masks], device=device)
    return _result(grid, grid.leaf_coords, masks)


@wp.func
def _box_word(row: wp.vec3i, lo: wp.vec3i, hi: wp.vec3i):
    # A mask word covers four consecutive y rows of eight z samples at fixed x.
    bits = wp.uint32(0)
    if lo[0] <= row[0] and row[0] <= hi[0] and lo[2] <= row[2] + 7 and row[2] <= hi[2]:
        z0 = wp.max(lo[2], row[2]) - row[2]
        z1 = wp.min(hi[2], row[2] + 7) - row[2]
        z_bits = wp.uint32((1 << (z1 + 1)) - (1 << z0))
        for j in range(4):
            if lo[1] <= row[1] + j and row[1] + j <= hi[1]:
                bits |= z_bits << wp.uint32(8 * j)
    return bits


@wp.kernel
def _clip(grid: Grid, lo: wp.vec3i, hi: wp.vec3i, masks: wp.array[wp.uint32]):
    word = wp.tid()
    leaf = word >> 4
    row = slot_coord(grid.leaf_coords[leaf], word << 5)
    masks[word] = _box_word(row, lo, hi) & _word(grid, leaf, word & 15)


def _bound(value):
    try:
        v = tuple(operator.index(i) for i in value)
    except TypeError as error:
        raise ValueError("bounds must have three integer coordinates") from error
    if len(v) != 3 or any(i < -(2**31) or i >= 2**31 for i in v):
        raise ValueError("bounds must have three int32 coordinates")
    return wp.vec3i(*v)


def clip_topology(grid: Grid, lower, upper) -> Grid:
    """Keep active voxels within the inclusive integer box [lower, upper].

    The result omits empty leaves and preserves rank order. An inverted bound on
    any axis selects the empty set.
    """
    lo, hi = _bound(lower), _bound(upper)
    device = grid.leaf_coords.device
    if any(lo[i] > hi[i] for i in range(3)):
        return build_blocks(wp.empty(0, wp.vec3i, device=device), "tree" if grid.directory.tree else "hash")
    masks = wp.empty(16 * len(grid.leaf_coords), dtype=wp.uint32, device=device)
    if len(masks):
        wp.launch(_clip, len(masks), [grid, lo, hi, masks], device=device)
    return _result(grid, grid.leaf_coords, masks)


@wp.kernel(enable_backward=False)
def _occupied_box_leaves(
    mask: wp.array3d[bool], lo: wp.vec3i, hi: wp.vec3i, origin: wp.vec3i, shape: wp.vec3i, flags: wp.array[int]
):
    i = wp.tid()
    p = _box_coord(origin, shape, i) * 8
    begin = wp.max(p, lo) - lo
    end = wp.min(p + wp.vec3i(7), hi) - lo
    for x in range(begin[0], end[0] + 1):
        for y in range(begin[1], end[1] + 1):
            for z in range(begin[2], end[2] + 1):
                if mask[x, y, z]:
                    flags[i] = 1
                    return


@wp.kernel(enable_backward=False)
def _box_masks(
    leaves: wp.array[wp.vec3i],
    lo: wp.vec3i,
    hi: wp.vec3i,
    mask: wp.array3d[bool],
    masks: wp.array[wp.uint32],
    counts: wp.array[int],
):
    word = wp.tid()
    row = slot_coord(leaves[word >> 4], word << 5)
    bits = _box_word(row, lo, hi)
    if mask.shape[0]:
        selected = wp.uint32(0)
        for k in range(32):
            bit = wp.uint32(1) << wp.uint32(k)
            if (bits & bit) != wp.uint32(0):
                p = (row + wp.vec3i(0, k >> 3, k & 7)) - lo
                if mask[p[0], p[1], p[2]]:
                    selected |= bit
        bits = selected
    masks[word] = bits
    counts[word] = wp.bit_count(bits)


def build_box(lower, upper, *, mask: wp.array | None = None, layout: str = "tree", device=None) -> Grid:
    """Build active integer voxel centers in the inclusive index box [lower, upper].

    A bool XYZ mask selects samples at offsets from lower. Its shape must equal
    the three nonnegative box lengths and may have noncontiguous strides. The
    output follows the mask device by default, or Warp's current device without
    a mask. Inverted bounds produce an empty grid. Empty leaves are omitted.
    Ranks follow z-fastest leaf order, then z-fastest storage within each leaf.
    """
    lo, hi = _bound(lower), _bound(upper)
    dims = tuple(max(0, hi[i] - lo[i] + 1) for i in range(3))
    if layout not in ("tree", "hash"):
        raise ValueError("layout must be 'tree' or 'hash'")
    if mask is not None:
        if not isinstance(mask, wp.array) or mask.dtype != wp.bool or mask.shape != dims:
            raise ValueError("expected a bool XYZ mask matching the inclusive box shape")
        if device is None:
            device = mask.device
        if wp.get_device(device) != mask.device:
            raise ValueError("mask must reside on the output device")
        _check_strides(mask.shape, mask.dtype, mask.strides)
    device = wp.get_device(device)
    if 0 in dims:
        return build_blocks(wp.empty(0, wp.vec3i, device=device), layout)
    origin = wp.vec3i(*(lo[i] >> 3 for i in range(3)))
    shape = wp.vec3i(*((hi[i] >> 3) - origin[i] + 1 for i in range(3)))
    flags = None
    if mask is not None:
        size = math.prod(shape)
        if size >= 2**31 - 1:
            raise ValueError("box leaf scan exceeds signed 32-bit addressing")
        flags = wp.zeros(size + 1, int, device=device)
        wp.launch(_occupied_box_leaves, size, [mask, lo, hi, origin, shape, flags], device=device, record_tape=False)
    leaves = _box_leaves(origin, shape, flags, device=device)
    if not len(leaves) or (mask is None and all(lo[i] % 8 == 0 and hi[i] % 8 == 7 for i in range(3))):
        return build_blocks(leaves, layout)
    if mask is None:
        mask = wp.empty((0, 0, 0), wp.bool, device=device)
    masks = wp.empty(16 * len(leaves), wp.uint32, device=device)
    counts = wp.zeros(len(masks) + 1, int, device=device)
    wp.launch(_box_masks, len(masks), [leaves, lo, hi, mask, masks, counts], device=device, record_tape=False)
    return _masked_grid(leaves, masks, counts, layout)
