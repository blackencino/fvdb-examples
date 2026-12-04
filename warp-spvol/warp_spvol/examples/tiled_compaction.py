# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Compact explicit material overrides after a sequence of edits."""

import warp as wp

import warp_spvol as sv
from warp_spvol._src._array import _scan_total, _select_coords
from warp_spvol._src.grid import _combine_coords
from warp_spvol._src.topology import _word
from warp_spvol.examples import tiled_material as mat


@wp.kernel(enable_backward=False)
def _mark_mixed(field: mat.TiledMaterial, keep: wp.array[int]):
    word = wp.tid()
    leaf = word >> 4
    first = leaf * 512
    expected = wp.uint32(0) - (_word(field.leaves, leaf, 0) & wp.uint32(1))
    if _word(field.leaves, leaf, word & 15) != expected:
        wp.atomic_or(keep, leaf, 1)
        return
    row = field.rows[first]
    for i in range(32):
        if field.rows[32 * word + i] != row:
            wp.atomic_or(keep, leaf, 1)
            return


@wp.kernel(enable_backward=False)
def _copy_mixed(
    field: mat.TiledMaterial,
    offsets: wp.array[int],
    coords: wp.array[wp.vec3i],
    active: wp.array[bool],
    rows: wp.array[int],
):
    i = wp.tid()
    leaf = i >> 9
    start = offsets[leaf]
    if start != offsets[leaf + 1]:
        slot = 512 * start + (i & 511)
        rows[slot] = field.rows[i]
        active[slot] = sv.rank_from_address(field.leaves, i) >= 0
        if (i & 511) == 0:
            coords[start] = field.leaves.leaf_coords[leaf]


@wp.func
def _entry(field: mat.TiledMaterial, origin: wp.vec3i, bits: int):
    if bits == 3:
        # At a uniform explicit leaf, any one of its 512 samples is representative.
        return mat.material_at(field, origin)
    return mat._inherited(field, origin, bits - 1)


@wp.kernel(enable_backward=False)
def _mark_overrides(
    field: mat.TiledMaterial, mixed: sv.Grid, coords: wp.array[wp.vec3i], bits: int, keep: wp.array[int]
):
    i = wp.tid()
    p = coords[i] * (1 << bits)
    if bits == 3 and sv.find_leaf(mixed.directory, p) >= 0:
        return
    keep[i] = int(not (_entry(field, p, bits) == mat._inherited(field, p, bits)))


@wp.kernel(enable_backward=False)
def _store_overrides(field: mat.TiledMaterial, coords: wp.array[wp.vec3i], bits: int, entries: wp.array[wp.vec2i]):
    i = wp.tid()
    entries[i] = _entry(field, coords[i] * (1 << bits), bits)


def compact_material(field):
    """Represent uniform explicit leaves as 8-wide tiles and remove redundant tile overrides.

    Activity and the stored row both participate in equality, even for inactive voxels.
    The returned material refers to the same external palette. It owns its row and tile
    arrays, so later edits to input row IDs do not affect it. Adjacent tiles stay separate.
    Promoting a few leaves can increase resident bytes when it creates a new tile directory.
    """
    device = field.rows.device
    layout = "tree" if field.leaves.directory.tree else "hash"
    n = len(field.leaves.leaf_coords)
    flags = wp.zeros(n + 1, int, device=device)
    if n:
        wp.launch(_mark_mixed, 16 * n, [field, flags], device=device)
    offsets, mixed = _scan_total(flags)
    coords = wp.empty(mixed, wp.vec3i, device=device)
    active = wp.empty(512 * mixed, bool, device=device)
    out = mat.TiledMaterial()
    out.background_row, out.material_count = field.background_row, field.material_count
    out.rows = wp.empty(512 * mixed, int, device=device)
    if mixed:
        wp.launch(_copy_mixed, 512 * n, [field, offsets, coords, active, out.rows], device=device)
    out.leaves = sv.build_grid(coords, active, layout)

    for name, bits in mat._TILE_LEVELS:
        candidates = sv.active_voxels(getattr(field, name).grid)
        if bits == 3:
            candidates = _combine_coords(candidates, field.leaves.leaf_coords)
        if len(candidates):
            keep = wp.zeros(len(candidates) + 1, int, device=device)
            wp.launch(_mark_overrides, len(candidates), [field, out.leaves, candidates, bits, keep], device=device)
            candidates = _select_coords(candidates, keep)
        layer = mat._allocate_tiles(sv.build_from_voxels(candidates, layout))
        ordered = sv.active_voxels(layer.grid)
        if len(ordered):
            wp.launch(_store_overrides, len(ordered), [field, ordered, bits, layer.entries], device=device)
        setattr(out, name, layer)
    return out
