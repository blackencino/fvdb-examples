# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Convert a resident negative-inside level set to a scalar density field."""

import math

import warp as wp

from ._array import _box_coord
from .field import ValueField, _read_slot, read_value, value_field
from .grid import Grid, _box_leaves, _combine_coords, _slot_count, find_leaf, slot_coord
from .topology import _result


@wp.func
def fog_density(phi: float, width: float) -> float:
    """Return the unit density ramp inside a signed surface. Width must be positive."""
    if phi >= 0.0:
        return 0.0
    if phi <= -width:
        return 1.0
    return -phi / width


@wp.kernel(enable_backward=False)
def _inside_tiles(signs: wp.array[wp.int8], flags: wp.array[int]):
    i = wp.tid()
    flags[i] = int(signs[i] < wp.int8(0))


@wp.kernel(enable_backward=False)
def _mask(field: ValueField, coords: wp.array[wp.vec3i], masks: wp.array[wp.uint32]):
    word = wp.tid()
    bits = wp.uint32(0)
    for b in range(32):
        p = slot_coord(coords[word >> 4], word * 32 + b)
        if read_value(field, p) <= 0.0:
            bits |= wp.uint32(1) << wp.uint32(b)
    masks[word] = bits


@wp.kernel
def _convert(field: ValueField, grid: Grid, out: wp.array[float]):
    i = wp.tid()
    out[i] = fog_density(read_value(field, slot_coord(grid.leaf_coords[i >> 9], i)), field.background)


def _check_width(field):
    if not math.isfinite(field.background) or field.background <= 0:
        raise ValueError("the level set needs a positive finite exterior truncation distance")


def level_set_to_fog(field: ValueField) -> ValueField:
    """Build a fog value field with the NanoVDB levelSetToFog convention.

    Negative distances ramp from zero at the surface to one at the negative
    truncation distance. Every interior and zero-distance sample is active,
    including zero-density samples exactly on the interface. Outside samples
    have zero density and are inactive. Input distances must be finite.

    The output uses ordinary value blocks throughout the occupied interior.
    Its storage therefore scales with the filled volume. Tape differentiates
    the ramp with the active mask fixed and uses a zero derivative at each end.
    """
    _check_width(field)
    device = field.values.device
    coords = field.grid.leaf_coords
    if len(field.tile_signs):
        if len(field.tile_signs) == 2**31 - 1:
            raise ValueError("signed tile scan exceeds signed 32-bit addressing")
        flags = wp.zeros(len(field.tile_signs) + 1, int, device=device)
        wp.launch(_inside_tiles, len(field.tile_signs), [field.tile_signs, flags], device=device, record_tape=False)
        interior = _box_leaves(field.tile_origin, field.tile_shape, flags)
        coords = _combine_coords(coords, interior)
    _slot_count(coords)
    masks = wp.empty(16 * len(coords), wp.uint32, device=device)
    if len(masks):
        wp.launch(_mask, len(masks), [field, coords, masks], device=device, record_tape=False)
    grid = _result(field.grid, coords, masks)
    density = wp.empty(512 * len(grid.leaf_coords), float, device=device, requires_grad=field.values.requires_grad)
    if len(density):
        wp.launch(_convert, len(density), [field, grid], [density], device=device)
    return value_field(grid, density)


@wp.kernel(enable_backward=False)
def _integrate_tiles(field: ValueField, count: wp.array[wp.int64], mass: wp.array[wp.float64], workers: int):
    n = wp.int64(0)
    worker = wp.tid()
    repeat = 1 + (field.tile_signs.shape[0] - 1 - worker) // workers
    for j in range(repeat):
        i = worker + j * workers
        if field.tile_signs[i] < wp.int8(0):
            tile = _box_coord(field.tile_origin, field.tile_shape, i)
            if find_leaf(field.grid.directory, tile * 8) < 0:
                n += wp.int64(512)
    if n:
        wp.atomic_add(count, 0, n)
        wp.atomic_add(mass, 0, wp.float64(n))


@wp.kernel
def _integrate_words(field: ValueField, count: wp.array[wp.int64], mass: wp.array[wp.float64]):
    word = wp.tid()
    leaf = field.grid.leaf_coords[word >> 4]
    added = int(0)
    change = wp.float64(0)
    for b in range(32):
        slot = word * 32 + b
        phi = _read_slot(field, slot_coord(leaf, slot), slot)
        added += int(phi <= 0.0)
        change += wp.float64(fog_density(phi, field.background))
    wp.atomic_add(count, 0, wp.int64(added))
    wp.atomic_add(mass, 0, change)


def measure_fog(field: ValueField) -> tuple[wp.array, wp.array]:
    """Return occupied voxel count and total ramp density without materializing the filled fog.

    Both outputs are one-element device arrays. The count is int64 and includes
    zero-density surface voxels. The float64 sum uses the same float32 densities
    as level_set_to_fog. Multiply by the physical voxel volume for an integral
    in world units. Missing negative tiles contribute 512 unit-density voxels
    each. Storage for the output is constant even for solids with billions of
    occupied voxels. Tape differentiates the density sum into active values on
    the unsaturated ramp, holding activity and background signs fixed.
    """
    _check_width(field)
    device = field.values.device
    count = wp.zeros(1, wp.int64, device=device)
    mass = wp.zeros(1, wp.float64, device=device, requires_grad=field.values.requires_grad)
    words = len(field.values) // 32
    if words:
        wp.launch(_integrate_words, words, [field], [count, mass], device=device)
    n = len(field.tile_signs)
    if n:
        workers = min(n, 65536)
        wp.launch(_integrate_tiles, workers, [field, count, mass, workers], device=device, record_tape=False)
    return count, mass
