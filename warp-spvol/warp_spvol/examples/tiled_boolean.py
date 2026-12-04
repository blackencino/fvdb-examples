# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Edit voxel occupancy across constant tiles and explicit leaves."""

import warp as wp

import warp_spvol as sv
from warp_spvol._src.grid import _combine_coords, _slot_count
from warp_spvol._src.topology import _combine_bits, _set_operation
from warp_spvol.examples import tiled_material as mat


@wp.kernel(enable_backward=False)
def _tile_entries(
    a: mat.TiledMaterial,
    b: mat.TiledMaterial,
    coords: wp.array[wp.vec3i],
    bits: int,
    op: int,
    entries: wp.array[wp.vec2i],
):
    i = wp.tid()
    origin = coords[i] * (1 << bits)
    # Resolve at this scale: a finer override at the sampled origin has its own output entry.
    left = mat._inherited(a, origin, bits - 1)
    right = mat._inherited(b, origin, bits - 1)
    active = int(_combine_bits(wp.uint32(left[1]), wp.uint32(right[1]), op))
    entries[i] = wp.vec2i(active, active)


@wp.kernel(enable_backward=False)
def _leaf_entries(
    a: mat.TiledMaterial,
    b: mat.TiledMaterial,
    leaves: wp.array[wp.vec3i],
    op: int,
    active: wp.array[bool],
    rows: wp.array[int],
):
    i = wp.tid()
    p = sv.slot_coord(leaves[i >> 9], i & 511)
    left, right = mat.material_at(a, p), mat.material_at(b, p)
    bit = _combine_bits(wp.uint32(left[1]), wp.uint32(right[1]), op)
    active[i] = bool(bit)
    rows[i] = int(bit)


def combine_material_masks(a, b, operation):
    """Build a reusable material mask for the union, intersection or difference of two fields.

    The output inherits A's directory layout. Row 1 is occupied and row 0 is empty,
    independent of either operand's palette. Each supplied tile and leaf is retained:
    an empty finer region can override an occupied parent. Only explicit leaves need
    voxel-wise evaluation. The resulting mask can be edited or traced again.
    """
    op = _set_operation(operation)
    device = a.leaves.leaf_coords.device
    if b.leaves.leaf_coords.device != device:
        raise ValueError("material masks must be on the same device")
    out = mat.TiledMaterial()
    out.background_row, out.material_count = 0, 2
    for name, bits in mat._TILE_LEVELS:
        layer = mat._allocate_tiles(sv.combine_topology(getattr(a, name).grid, getattr(b, name).grid, "union"))
        coords = sv.active_voxels(layer.grid)
        if len(coords):
            wp.launch(_tile_entries, len(coords), [a, b, coords, bits, op, layer.entries], device=device)
        setattr(out, name, layer)
    leaves = _combine_coords(a.leaves.leaf_coords, b.leaves.leaf_coords)
    slots = _slot_count(leaves)
    active = wp.empty(slots, bool, device=device)
    out.rows = wp.empty(slots, int, device=device)
    if slots:
        wp.launch(_leaf_entries, slots, [a, b, leaves, op, active, out.rows], device=device)
    out.leaves = sv.build_grid(leaves, active, "tree" if a.leaves.directory.tree else "hash")
    return out
