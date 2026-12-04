# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Extend a two-sided signed foreground band into inactive voxel and tile backgrounds."""

import math

import warp as wp

from ._array import _box_coord
from .field import ValueField, _read_slot, value_field
from .grid import Grid, find_leaf, rank_from_address, slot_coord, voxel_address


@wp.kernel(enable_backward=False)
def _scan_columns(
    source: ValueField,
    origin: wp.vec3i,
    shape: wp.vec3i,
    words: wp.array[wp.uint32],
    tiles: wp.array[wp.int8],
    invalid: wp.array[int],
):
    column, lane = wp.tid()
    x, y = column // shape[1], column % shape[1]
    inside = bool(False)
    for z in range(shape[2]):
        cell = origin + wp.vec3i(x, y, z)
        leaf = find_leaf(source.grid.directory, cell * 8)
        tile = column * shape[2] + z
        if leaf < 0:
            if lane == 36:
                tiles[tile] = wp.int8(-1) if inside else wp.int8(1)
        else:
            start = (leaf << 9) + 8 * lane
            bits = wp.uint32(0)
            for k in range(8):
                slot = start + k
                if rank_from_address(source.grid, slot) >= 0:
                    v = source.values[slot]
                    if not wp.isfinite(v):
                        wp.atomic_or(invalid, 0, 1)
                    inside = v < 0.0
                if inside:
                    bits |= wp.uint32(1) << wp.uint32(k)
                # A sign per tile suffices in a missing leaf. At stored leaves
                # choose the center to give active samples a tile background.
                if lane == 36 and k == 4:
                    tiles[tile] = wp.int8(-1) if inside else wp.int8(1)
            if bits and words.shape[0]:
                wp.atomic_or(words, start >> 5, bits << wp.uint32(start & 31))


@wp.kernel(enable_backward=False)
def _check_voxels(field: ValueField, invalid: wp.array[int]):
    i = wp.tid()
    p = slot_coord(field.grid.leaf_coords[i >> 9], i)
    inside = _read_slot(field, p, i) < 0.0
    active = rank_from_address(field.grid, i) >= 0
    for axis in range(wp.static(3)):
        for step in range(wp.static(2)):
            d = 2 * step - 1
            local = p[axis] & 7
            # Each interior face belongs to its lower voxel. Visit both outer faces because the next leaf can be missing.
            if d > 0 or local == 0:
                other_inside = bool(False)
                other_active = bool(False)
                if (d > 0 and p[axis] < 2147483647) or (d < 0 and p[axis] > -2147483648):
                    q = wp.vec3i(p)
                    q[axis] += d
                    slot = i + d * (1 << ((2 - axis) * 3))
                    if local + d < 0 or local + d >= 8:
                        slot = voxel_address(field.grid, q)
                    other_inside = _read_slot(field, q, slot) < 0.0
                    other_active = rank_from_address(field.grid, slot) >= 0
                if inside != other_inside and not (active and other_active):
                    wp.atomic_or(invalid, 0, 2)
                    return


@wp.kernel(enable_backward=False)
def _check_missing(grid: Grid, origin: wp.vec3i, shape: wp.vec3i, signs: wp.array[wp.int8], invalid: wp.array[int]):
    i = wp.tid()
    cell = _box_coord(origin, shape, i)
    if signs[i] > wp.int8(0) or find_leaf(grid.directory, cell * 8) >= 0:
        return
    for axis in range(wp.static(3)):
        for step in range(wp.static(2)):
            d = 2 * step - 1
            local = cell[axis] - origin[axis] + d
            if local < 0 or local >= shape[axis]:
                wp.atomic_or(invalid, 0, 2)
                return
            q = wp.vec3i(cell)
            q[axis] += d
            stride = wp.vec3i(shape[1] * shape[2], shape[2], 1)
            if signs[i + d * stride[axis]] > wp.int8(0) and find_leaf(grid.directory, q * 8) < 0:
                wp.atomic_or(invalid, 0, 2)
                return


def signed_flood_fill(field: ValueField) -> ValueField:
    """Infer signed inactive values from a closed, two-sided band of finite scalar samples.

    Every face across which the sign changes must have two active endpoints.
    Zero is nonnegative. The exterior is positive, including beyond the int32
    voxel lattice. Opposite signs adjoining an inactive endpoint are rejected.
    Entirely absent components and unsigned foreground data cannot identify an
    interior. The active samples need not be exact distances.

    Return a field sharing the input topology and active values. Its inactive
    magnitudes equal the positive finite exterior background. Signs are computed
    from foreground values along z columns, checked across faces, and frozen
    for differentiation. Re-run after changes to foreground signs or topology.
    Storage includes one sign byte per leaf of the allocated bounding box and
    one bit per stored slot of a masked grid. Reads outside the box are exterior.
    """
    if not math.isfinite(field.background) or field.background <= 0.0:
        raise ValueError("signed flood fill requires a positive finite background")
    grid = field.grid
    device = field.values.device
    result = value_field(grid, field.values, field.background)
    if grid.active_count == 0:
        return result
    lo, hi = grid.directory.leaf_min, grid.directory.leaf_max
    shape = tuple(int(hi[k]) - int(lo[k]) + 1 for k in range(3))
    ntile = math.prod(shape)
    if ntile > 2**31 - 1:
        raise ValueError("signed flood fill exceeds 32-bit leaf sign-table addressing")
    result.tile_origin, result.tile_shape = lo, wp.vec3i(*shape)
    result.tile_signs = wp.empty(ntile, wp.int8, device=device)
    if len(grid.masks):
        result._negative_slots = wp.zeros(len(grid.masks), wp.uint32, device=device)
    invalid = wp.zeros(1, int, device=device)
    args = [field, lo, result.tile_shape, result._negative_slots, result.tile_signs, invalid]
    wp.launch(_scan_columns, (shape[0] * shape[1], 64), args, device=device, record_tape=False)
    wp.launch(_check_voxels, len(field.values), [result, invalid], device=device, record_tape=False)
    wp.launch(
        _check_missing,
        ntile,
        [grid, lo, result.tile_shape, result.tile_signs, invalid],
        device=device,
        record_tape=False,
    )
    status = int(invalid.numpy()[0])
    if status & 1:
        raise ValueError("signed flood fill requires finite active values")
    if status & 2:
        raise ValueError("the band must contain both endpoints of every sign-changing voxel face")
    return result
