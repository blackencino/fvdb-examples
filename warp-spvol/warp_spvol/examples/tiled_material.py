# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Measure a piecewise-constant material with sparse voxel overrides.

The three constant-tile layers have the widths of the VDB hierarchy. A tile
stores a material row and activity independently. An explicit leaf overrides
even inactive sites in its 8³ region. Moving a material parameter changes every
site that refers to that row without rebuilding topology or a histogram.
"""

import argparse
import operator
from typing import Any

import warp as wp

import warp_spvol as sv
from warp_spvol._src._array import _check_strides

_TILE_LEVELS = (("root_tiles", 12), ("upper_tiles", 7), ("lower_tiles", 3))


@wp.struct
class Tiles:
    grid: sv.Grid
    # One (feature row, activity) pair per defined tile in compact grid order.
    entries: wp.array[wp.vec2i]


@wp.struct
class TiledMaterial:
    root_tiles: Tiles  # 4096³ voxels
    upper_tiles: Tiles  # 128³ voxels
    lower_tiles: Tiles  # 8³ voxels
    leaves: sv.Grid
    rows: wp.array[int]  # includes inactive slots in every explicit leaf
    background_row: int
    material_count: int


@wp.func
def _tile_coord(p: wp.vec3i, bits: int):
    return wp.vec3i(p[0] >> bits, p[1] >> bits, p[2] >> bits)


@wp.func
def _lookup(tiles: Tiles, p: wp.vec3i, bits: int):
    rank = sv.voxel_index(tiles.grid, _tile_coord(p, bits))
    if rank >= 0:
        return tiles.entries[rank]
    return wp.vec2i(-1, 0)


@wp.func
def _inherited(field: TiledMaterial, p: wp.vec3i, finer_than: int):
    if finer_than < 3:
        entry = _lookup(field.lower_tiles, p, 3)
        if entry[0] >= 0:
            return entry
    if finer_than < 7:
        entry = _lookup(field.upper_tiles, p, 7)
        if entry[0] >= 0:
            return entry
    if finer_than < 12:
        entry = _lookup(field.root_tiles, p, 12)
        if entry[0] >= 0:
            return entry
    return wp.vec2i(field.background_row, 0)


@wp.func
def material_at(field: TiledMaterial, p: wp.vec3i):
    """Return the feature row and activity at a signed voxel coordinate."""
    slot = sv.voxel_address(field.leaves, p)
    if slot >= 0:
        return wp.vec2i(field.rows[slot], int(sv.rank_from_address(field.leaves, slot) >= 0))
    return _inherited(field, p, 0)


@wp.kernel(enable_backward=False)
def _map_tiles(
    origins: wp.array[wp.vec3i],
    data: wp.array[wp.vec2i],
    bits: int,
    materials: int,
    coords: wp.array[wp.vec3i],
    invalid: wp.array[int],
):
    i = wp.tid()
    p = origins[i]
    c = _tile_coord(p, bits)
    entry = data[i]
    if (
        not (c * (1 << bits) == p)
        or not (0 <= entry[0] and entry[0] < materials)
        or not (0 <= entry[1] and entry[1] <= 1)
    ):
        wp.atomic_or(invalid, 0, 1)
    coords[i] = c


@wp.kernel(enable_backward=False)
def _assign(grid: sv.Grid, coords: wp.array[wp.vec3i], data: wp.array[wp.vec2i], entries: wp.array[wp.vec2i]):
    i = wp.tid()
    entries[sv.voxel_index(grid, coords[i])] = data[i]


def _allocate_tiles(grid):
    layer = Tiles()
    layer.grid = grid
    layer.entries = wp.empty(grid.active_count, wp.vec2i, device=grid.leaf_coords.device)
    return layer


def _layer(bits, origins, data, material_count, layout):
    device = origins.device
    if origins.dtype != wp.vec3i or origins.ndim != 1:
        raise ValueError("expected flat int32 voxel origins")
    if data.device != device or data.dtype != wp.vec2i or data.shape != origins.shape:
        raise ValueError("expected one integer row and activity pair per tile on the same device")
    _check_strides(origins.shape, origins.dtype, origins.strides)
    _check_strides(data.shape, data.dtype, data.strides)
    coords = wp.empty(len(origins), wp.vec3i, device=device)
    if len(coords):
        invalid = wp.zeros(1, int, device=device)
        wp.launch(
            _map_tiles,
            len(coords),
            [origins, data, bits, material_count, coords, invalid],
            device=device,
        )
        if invalid.numpy()[0]:
            raise ValueError("tile origins must be aligned and material rows and activity must be valid")
    grid = sv.build_from_voxels(coords, layout)
    if grid.active_count != len(coords):
        raise ValueError("duplicate origins in one tile layer")
    layer = _allocate_tiles(grid)
    if len(coords):
        wp.launch(_assign, len(coords), [grid, coords, data, layer.entries], device=device)
    return layer


@wp.kernel(enable_backward=False)
def _check_rows(rows: wp.array[int], materials: int, invalid: wp.array[int]):
    i = wp.tid()
    if rows[i] < 0 or rows[i] >= materials:
        wp.atomic_or(invalid, 0, 1)


def tiled_material(layers, leaves, rows, material_count, *, background_row=0):
    """Bind three (voxel origins, row/activity) pairs, in widths 4096, 128, 8.

    leaves is an ordinary sparse Grid. rows holds one integer feature row per
    slot of each explicit leaf, including its inactive slots. The unbounded
    exterior is inactive and its sampled value comes from background_row. The
    explicit row array is borrowed. Keep all row IDs in range and recompute
    material weights when rows or activity change.
    """
    background_row, material_count = operator.index(background_row), operator.index(material_count)
    if not 0 <= background_row < material_count < 2**31:
        raise ValueError("expected a valid exterior material row and material count")
    device = leaves.leaf_coords.device
    slots = len(leaves.leaf_coords) * 512
    if rows.device != device or rows.dtype != wp.int32 or rows.shape != (slots,):
        raise ValueError("expected one int32 material row per explicit leaf slot on the grid device")
    _check_strides(rows.shape, rows.dtype, rows.strides)
    if slots:
        invalid = wp.zeros(1, int, device=device)
        wp.launch(_check_rows, slots, [rows, material_count, invalid], device=device)
        if invalid.numpy()[0]:
            raise ValueError("explicit leaf contains an invalid material row")
    layout = "tree" if leaves.directory.tree else "hash"
    layers = tuple(layers)
    if len(layers) != 3 or any(pos.device != device for pos, _ in layers):
        raise ValueError("expected three tile layers on the explicit leaf device")
    field = TiledMaterial()
    for (name, bits), (pos, entries) in zip(_TILE_LEVELS, layers, strict=True):
        setattr(field, name, _layer(bits, pos, entries, material_count, layout))
    field.leaves, field.rows = leaves, rows
    field.background_row, field.material_count = background_row, material_count
    return field


@wp.kernel(enable_backward=False)
def _tile_weights(
    field: TiledMaterial, tiles: Tiles, origins: wp.array[wp.vec3i], bits: int, weights: wp.array[wp.int64]
):
    i = wp.tid()
    parent = _inherited(field, origins[i] * (1 << bits), bits)
    child = tiles.entries[i]
    volume = wp.int64(1) << wp.int64(3 * bits)
    if parent[1] != 0:
        wp.atomic_add(weights, parent[0], -volume)
    if child[1] != 0:
        wp.atomic_add(weights, child[0], volume)


@wp.kernel(enable_backward=False)
def _leaf_weights(field: TiledMaterial, weights: wp.array[wp.int64]):
    slot = wp.tid()
    if slot % 512 == 0:
        p = field.leaves.leaf_coords[slot >> 9] * 8
        parent = _inherited(field, p, 0)
        if parent[1] != 0:
            wp.atomic_add(weights, parent[0], wp.int64(-512))
    if sv.rank_from_address(field.leaves, slot) >= 0:
        wp.atomic_add(weights, field.rows[slot], wp.int64(1))


def material_weights(field):
    """Return exact int64 occupied-voxel counts per material, reusable across feature updates.

    A conservative sum of region capacities bounds every intermediate atomic accumulation.
    """
    layers = [(bits, getattr(field, name)) for name, bits in _TILE_LEVELS]
    # Bound intermediate signed sums even when coarse and fine writes reach a row in a different order.
    bound = sum(layer.grid.active_count * (1 << (3 * bits)) for bits, layer in layers) + len(field.rows)
    if bound > 2**63 - 1:
        raise ValueError("material counts exceed this example's signed 64-bit capacity")
    device = field.rows.device
    weights = wp.zeros(field.material_count, wp.int64, device=device)
    for bits, layer in layers:
        if layer.grid.active_count:
            coords = sv.active_voxels(layer.grid)
            wp.launch(_tile_weights, len(coords), [field, layer, coords, bits, weights], device=device)
    if len(field.rows):
        wp.launch(_leaf_weights, len(field.rows), [field, weights], device=device)
    return weights


@wp.kernel
def _integrate(weights: wp.array[wp.int64], values: wp.array[Any], out: wp.array[wp.float64]):
    i = wp.tid()
    if weights[i] != wp.int64(0):
        wp.atomic_add(out, 0, wp.float64(weights[i]) * wp.float64(values[i]))


def material_integral(weights, values):
    """Integrate a scalar material parameter using float64 products and accumulation.

    The integer weights remain exact. Conversion to float64 rounds counts above 2**53
    when they fall between representable floating-point integers.
    """
    if weights.ndim != 1 or weights.dtype != wp.int64:
        raise ValueError("expected one int64 occupancy count per material")
    if values.shape != weights.shape or values.device != weights.device or values.dtype not in (wp.float32, wp.float64):
        raise ValueError("expected one scalar per material on the weights device")
    for a in (weights, values):
        _check_strides(a.shape, a.dtype, a.strides)
    out = wp.zeros(1, wp.float64, device=values.device, requires_grad=values.requires_grad)
    if len(values):
        wp.launch(_integrate, len(values), [weights, values], [out], device=values.device)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    device = parser.parse_args().device
    empty = wp.empty(0, wp.vec3i, device=device)
    no_entries = wp.empty(0, wp.vec2i, device=device)
    origin = wp.zeros(1, wp.vec3i, device=device)
    field = tiled_material(
        (
            (origin, wp.array([[1, 1]], wp.vec2i, device=device)),
            (origin, wp.array([[2, 0]], wp.vec2i, device=device)),
            (empty, no_entries),
        ),
        sv.build_blocks(empty),
        wp.empty(0, int, device=device),
        3,
    )
    weights = material_weights(field)
    values = wp.array([5.0, 2.0, -1.0], wp.float64, device=device, requires_grad=True)
    with wp.Tape() as tape:
        loss = material_integral(weights, values)
    tape.backward(loss=loss)
    print("Occupied sites per material", weights.numpy())
    print("Integrated value", loss.numpy()[0])
    print("Derivative per material", values.grad.numpy())


if __name__ == "__main__":
    main()
