# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Binary morphology of sparse active-voxel masks."""

import operator

import warp as wp

from ._array import _scan_total
from .grid import Grid, _unique_keys, find_leaf, rank_from_address, slot_coord
from .topology import _result, _word


@wp.func
def _delta(k: int):
    return wp.vec3i(k // 9 - 1, (k // 3) % 3 - 1, k % 3 - 1)


@wp.func
def _source_leaf(grid: Grid, p: wp.vec3i):
    if wp.min(p) < -(1 << 28) or wp.max(p) >= 1 << 28:
        return -1
    return find_leaf(grid.directory, p * 8)


@wp.func
def _touches(grid: Grid, leaf: int, d: wp.vec3i):
    # A neighbor can receive voxels only from the face, edge, or corner facing it.
    if grid.masks.shape[0] == 0:
        return True
    z = ~wp.uint32(0)
    if d[2] != 0:
        z = wp.uint32(0x01010101) << wp.uint32(wp.where(d[2] < 0, 0, 7))
    for x in range(wp.where(d[0] > 0, 7, 0), wp.where(d[0] < 0, 1, 8)):
        if d[1] == 0:
            if (grid.masks[leaf * 16 + 2 * x] | grid.masks[leaf * 16 + 2 * x + 1]) & z:
                return True
        elif d[1] < 0:
            if grid.masks[leaf * 16 + 2 * x] & z & wp.uint32(255):
                return True
        elif grid.masks[leaf * 16 + 2 * x + 1] & z & (wp.uint32(255) << wp.uint32(24)):
            return True
    return False


@wp.kernel(enable_backward=False)
def _frontier(grid: Grid, axes: int, positive_only: bool, flags: wp.array[wp.uint32], counts: wp.array[int]):
    i = wp.tid()
    p = grid.leaf_coords[i]
    bits = wp.uint32(0)
    for k in range(27):
        d = _delta(k)
        order = wp.abs(d[0]) + wp.abs(d[1]) + wp.abs(d[2])
        if order > 0 and order <= axes and (not positive_only or wp.min(d) >= 0):
            q = p + d
            if wp.min(q) >= -(1 << 28) and wp.max(q) < 1 << 28:
                if _touches(grid, i, d) and find_leaf(grid.directory, q * 8) < 0:
                    bits |= wp.uint32(1) << wp.uint32(k)
    flags[i] = bits
    counts[i] = wp.bit_count(bits)


@wp.kernel(enable_backward=False)
def _emit(leaves: wp.array[wp.vec3i], flags: wp.array[wp.uint32], offsets: wp.array[int], out: wp.array[wp.vec3i]):
    i = wp.tid()
    p = leaves[i]
    out[i] = p
    bits = flags[i]
    j = leaves.shape[0] + offsets[i]
    while bits != wp.uint32(0):
        first = bits & (~bits + wp.uint32(1))
        out[j] = p + _delta(wp.bit_count(first - wp.uint32(1)))
        j += 1
        bits ^= first


def _dilated_leaves(grid, axes, *, positive_only=False):
    leaves = grid.leaf_coords
    device = leaves.device
    flags = wp.empty(len(leaves), wp.uint32, device=device)
    counts = wp.zeros(len(leaves) + 1, int, device=device)
    wp.launch(_frontier, len(leaves), [grid, axes, positive_only, flags, counts], device=device, record_tape=False)
    offsets, n = _scan_total(counts)
    if n == 0:
        return leaves
    candidates = wp.empty(len(leaves) + n, wp.vec3i, device=device)
    wp.launch(_emit, len(leaves), [leaves, flags, offsets, candidates], device=device, record_tape=False)
    unique, _ = _unique_keys(candidates)
    return unique


@wp.kernel(enable_backward=False)
def _neighbors(grid: Grid, leaves: wp.array[wp.vec3i], ids: wp.array2d[int]):
    i, k = wp.tid()
    ids[i, k] = _source_leaf(grid, leaves[i] + _delta(k))


@wp.func
def _row(grid: Grid, i: int, x: int, y: int):
    w = _word(grid, i, 2 * (x & 7) + ((y & 7) >> 2))
    return (w >> wp.uint32((y & 3) * 8)) & wp.uint32(255)


@wp.func
def _z_neighbors(grid: Grid, ids: wp.array2d[int], leaf: int, k: int, w: int, center: wp.uint32, flip: wp.uint32):
    # A word has four independent rows of eight z bits. Only their end bits cross leaves.
    lo = _word(grid, ids[leaf, k - 1], w) ^ flip
    hi = _word(grid, ids[leaf, k + 1], w) ^ flip
    low_bits = wp.uint32(0x01010101)
    high_bits = low_bits << wp.uint32(7)
    left = ((center << wp.uint32(1)) & ~low_bits) | ((lo >> wp.uint32(7)) & low_bits)
    right = ((center >> wp.uint32(1)) & ~high_bits) | ((hi << wp.uint32(7)) & high_bits)
    return center | left | right


@wp.kernel(enable_backward=False)
def _stencil(grid: Grid, ids: wp.array2d[int], axes: int, dilate: bool, out: wp.array[wp.uint32]):
    word = wp.tid()
    leaf = word >> 4
    half = word & 1  # y rows 0..3 or 4..7
    # Erosion is complemented dilation of the complement, including absent source leaves.
    flip = wp.where(dilate, wp.uint32(0), ~wp.uint32(0))
    result = wp.uint32(0)
    for dx in range(-1, 2):
        x = ((word >> 1) & 7) + dx
        w = 2 * (x & 7) + half
        k = 9 * ((x >> 3) + 1) + 4  # (source x leaf offset, 0, 0)
        center = _word(grid, ids[leaf, k], w) ^ flip
        remaining = axes - wp.abs(dx)
        plane = center
        if remaining > 0:
            plane = _z_neighbors(grid, ids, leaf, k, w, center, flip)
            # Shift by one y row. Each carry is a full byte from the adjoining
            # word, in this leaf or across its y face.
            k_lo = k - 3 * (1 - half)
            k_hi = k + 3 * half
            lo = _word(grid, ids[leaf, k_lo], w ^ 1) ^ flip
            hi = _word(grid, ids[leaf, k_hi], w ^ 1) ^ flip
            if remaining >= 2:
                center = plane
                lo = _z_neighbors(grid, ids, leaf, k_lo, w ^ 1, lo, flip)
                hi = _z_neighbors(grid, ids, leaf, k_hi, w ^ 1, hi, flip)
            plane |= (center << wp.uint32(8)) | (lo >> wp.uint32(24))
            plane |= (center >> wp.uint32(8)) | (hi << wp.uint32(24))
        result |= plane
    out[word] = result ^ flip


_MAX_LEAVES = (2**31 - 1) // 512


@wp.func
def _leaf_span(p: int, radius: int):
    lo = wp.max(wp.int64(p) - wp.int64(radius), wp.int64(-2147483648)) >> wp.int64(3)
    hi = wp.min(wp.int64(p) + wp.int64(radius), wp.int64(2147483647)) >> wp.int64(3)
    return wp.vec2i(int(lo), int(hi))


@wp.func
def _exceeds_footprint_limit(p: wp.vec3i, radius: int, axes: int):
    # A radius-r ball consists of offsets with max(abs(offset)) <= r and
    # sum(abs(offset)) <= axes*r. A leaf intersects it when its nearest voxel does.
    xs, ys, zs = _leaf_span(p[0], radius), _leaf_span(p[1], radius), _leaf_span(p[2], radius)
    cube = wp.int64(xs[1] - xs[0] + 1) * wp.int64(ys[1] - ys[0] + 1) * wp.int64(zs[1] - zs[0] + 1)
    if cube <= wp.int64(wp.static(_MAX_LEAVES)):
        return False
    if axes == 3:
        return True
    total = wp.int64(0)
    for lx in range(xs[0], xs[1] + 1):
        dx = wp.max(wp.max(wp.int64(8 * lx) - wp.int64(p[0]), wp.int64(p[0]) - wp.int64(8 * lx + 7)), wp.int64(0))
        for ly in range(ys[0], ys[1] + 1):
            dy = wp.max(wp.max(wp.int64(8 * ly) - wp.int64(p[1]), wp.int64(p[1]) - wp.int64(8 * ly + 7)), wp.int64(0))
            remaining = wp.min(wp.int64(radius), wp.int64(axes * radius) - dx - dy)
            if remaining >= wp.int64(0):
                zrange = _leaf_span(p[2], int(remaining))
                total += wp.int64(zrange[1] - zrange[0] + 1)
        if total > wp.int64(wp.static(_MAX_LEAVES)):
            return True
    return False


@wp.kernel(enable_backward=False)
def _check_footprint(grid: Grid, radius: int, axes: int, oversized: wp.array[int]):
    i = wp.tid()
    if rank_from_address(grid, i) >= 0:
        p = slot_coord(grid.leaf_coords[i >> 9], i)
        if _exceeds_footprint_limit(p, radius, axes):
            wp.atomic_or(oversized, 0, 1)


def _ball_size(radius, axes):
    if axes == 1:
        return (4 * radius**3 + 6 * radius**2 + 8 * radius + 3) // 3
    if axes == 2:
        return (2 * radius + 1) ** 3 - 8 * radius * (radius + 1) * (radius + 2) // 6
    return (2 * radius + 1) ** 3


def _check_dilation_size(grid, radius, axes):
    # Ordinary stencils cannot exceed the leaf-address limit from one seed.
    if not grid.active_count or ((2 * radius + 15) // 8) ** 3 <= _MAX_LEAVES:
        return
    # All samples in a touched leaf lie within seven additional voxels per
    # axis, so padding by 21 in the Manhattan budget covers every dense slot.
    if axes < 3 and _ball_size(radius + (21 + axes - 1) // axes, axes) <= 2**31 - 1:
        return
    # Even at an int32 corner, a ball contains a positive-octant cube with
    # this many leaves per axis. This also bounds radius before passing it to Warp.
    if (min(axes * radius // 3, 2**31) // 8 + 1) ** 3 <= _MAX_LEAVES:
        # Away from lattice edges a seed always reaches the full stencil ball.
        directory = grid.directory
        clipped = any(
            lo * 8 - radius < -(2**31) or hi * 8 + 7 + radius >= 2**31
            for lo, hi in zip(directory.leaf_min, directory.leaf_max, strict=True)
        )
        if not clipped and _ball_size(radius, axes) > 2**31 - 1:
            raise ValueError("dilated footprint exceeds signed 32-bit leaf addresses")
        device = grid.leaf_coords.device
        oversized = wp.zeros(1, int, device=device)
        wp.launch(
            _check_footprint,
            512 * len(grid.leaf_coords),
            [grid, radius, axes, oversized],
            device=device,
            record_tape=False,
        )
        if not oversized.numpy()[0]:
            return
    raise ValueError("dilated footprint exceeds signed 32-bit leaf addresses")


def _morph(grid, radius, neighbors, dilate):
    radius = operator.index(radius)
    if radius < 0:
        raise ValueError("radius must be a nonnegative integer")
    neighbors = operator.index(neighbors)
    if neighbors not in (6, 18, 26):
        raise ValueError("neighbors must be 6, 18 or 26")
    axes = {6: 1, 18: 2, 26: 3}[neighbors]
    if dilate:
        _check_dilation_size(grid, radius, axes)
    device = grid.leaf_coords.device
    for _ in range(radius):
        if not grid.active_count:
            # Empty allocated leaves can be passed in from build_grid.
            if len(grid.leaf_coords):
                grid = _result(grid, wp.empty(0, wp.vec3i, device=device), wp.empty(0, wp.uint32, device=device))
            break
        leaves = _dilated_leaves(grid, axes) if dilate else grid.leaf_coords
        ids = wp.empty((len(leaves), 27), int, device=device)
        wp.launch(_neighbors, ids.shape, [grid, leaves, ids], device=device, record_tape=False)
        masks = wp.empty(16 * len(leaves), wp.uint32, device=device)
        wp.launch(_stencil, len(masks), [grid, ids, axes, dilate, masks], device=device, record_tape=False)
        grid = _result(grid, leaves, masks)
    return grid


def dilate_topology(grid: Grid, radius: int = 1, neighbors: int = 26) -> Grid:
    """Grow the active set by radius iterations of a 6-, 18-, or 26-connected voxel stencil.

    Six uses faces, 18 includes edges and 26 also includes corners. Iterations cross
    leaf boundaries. Outside the signed int32 coordinate lattice is inactive and
    output is clipped to that lattice. Radius zero preserves the input grid.
    Each step filters sixteen uint32 mask words per candidate leaf and exchanges
    boundary bits with neighboring leaves. Candidate coordinates name leaves.
    """
    return _morph(grid, radius, neighbors, True)


def erode_topology(grid: Grid, radius: int = 1, neighbors: int = 26) -> Grid:
    """Keep voxels whose full stencil is active through radius successive erosions.

    Connectivity and lattice bounds follow dilate_topology. Positive-radius results
    omit empty leaves and retain the input's directory layout.
    """
    return _morph(grid, radius, neighbors, False)
