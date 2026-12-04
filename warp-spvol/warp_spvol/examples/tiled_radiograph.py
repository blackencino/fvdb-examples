# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Integrate a piecewise-constant material along finite rays with hierarchical skipping."""

import argparse

import warp as wp

import warp_spvol as sv
from warp_spvol._src._array import _check_strides, _scan_total
from warp_spvol._src.rays import (
    _advance_cell,
    _cell_exit,
    _clip,
    _entry_cell,
    _may_round_planes,
    _scaled_direction,
    _unresolved_suffix,
)
from warp_spvol.examples import tiled_material as app


@wp.struct
class MaterialTraversal:
    field: app.TiledMaterial
    # Only parents containing a finer override need a smaller DDA step.
    root_branches: sv.Grid
    upper_branches: sv.Grid


def prepare_traversal(field):
    """Group the material's existing finer overrides by ancestor coordinate."""
    layout = "tree" if field.leaves.directory.tree else "hash"
    fine = sv.build_from_voxels(field.leaves.leaf_coords, layout)
    all_fine = sv.combine_topology(fine, field.lower_tiles.grid, "union")
    traversal = MaterialTraversal()
    traversal.field = field
    traversal.upper_branches = sv.coarsen_grid(all_fine, 16)
    parents = sv.combine_topology(field.upper_tiles.grid, traversal.upper_branches, "union")
    traversal.root_branches = sv.coarsen_grid(parents, 32)
    return traversal


@wp.func
def material_region(index: MaterialTraversal, p: wp.vec3i):
    """Return the material row, activity and aligned constant-region width at p."""
    field = index.field
    if sv.voxel_index(index.root_branches, app._tile_coord(p, 12)) < 0:
        entry = app._inherited(field, p, 7)
        return wp.vec3i(entry[0], entry[1], 4096)
    if sv.voxel_index(index.upper_branches, app._tile_coord(p, 7)) < 0:
        entry = app._inherited(field, p, 3)
        return wp.vec3i(entry[0], entry[1], 128)
    slot = sv.voxel_address(field.leaves, p)
    if slot >= 0:
        return wp.vec3i(field.rows[slot], int(sv.rank_from_address(field.leaves, slot) >= 0), 1)
    entry = app._inherited(field, p, 0)
    return wp.vec3i(entry[0], entry[1], 8)


@wp.struct
class MaterialSegments:
    offsets: wp.array[wp.int64]
    rows: wp.array[int]
    lengths: wp.array[wp.float64]


def _make_trace(mode):
    @wp.kernel(enable_backward=False)
    def trace(
        index: MaterialTraversal,
        starts: wp.array[wp.vec3d],
        ends: wp.array[wp.vec3d],
        counts: wp.array[wp.int64],
        segments: MaterialSegments,
        density: wp.array[wp.float64],
        integral: wp.array[wp.vec2d],
        work: wp.array[wp.vec2l],
        invalid: wp.array[int],
    ):
        i = wp.tid()
        o, target = starts[i], ends[i]
        delta = target - o
        span = wp.max(wp.abs(delta))
        low, high = wp.vec3i(-2147483648), wp.vec3l(wp.int64(2147483648))
        if not wp.isfinite(o) or not wp.isfinite(target) or span == wp.float64(0):
            return
        if not wp.isfinite(span):
            wp.atomic_or(invalid, 0, 1)
            return
        d = _scaled_direction(delta, span)
        length = wp.length(d)
        bounds = _clip(o, d, low, high)
        t = bounds[0]
        stop = wp.min(span, bounds[1])
        if stop < t:
            return
        if _unresolved_suffix(stop, o, d, low, high):
            wp.atomic_or(invalid, 0, 1)
            return
        if stop == t:
            return
        p = _entry_cell(o, d, t, low, high)
        may_round = _may_round_planes(o, d, low, high)
        n = wp.int64(0)
        active = wp.float64(0)
        total = wp.float64(0)
        steps = wp.int64(0)
        single = wp.int64(0)
        while t < stop:
            region = material_region(index, p)
            width = region[2]
            leave, cross, boundary = _cell_exit(p, width, o, d, t, stop, may_round)
            if region[1] and leave > t:
                distance = (leave - t) * length
                if wp.static(mode == "fill"):
                    j = int(segments.offsets[i] + n)
                    segments.rows[j] = region[0]
                    segments.lengths[j] = distance
                if wp.static(mode == "integral"):
                    active += distance
                    total += distance * density[region[0]]
                n += wp.int64(1)
            if wp.static(mode == "integral"):
                steps += wp.int64(1)
                single += wp.int64(width == 1)
            if leave >= stop:
                break
            p = _advance_cell(p, width, o, d, leave, cross, boundary, low, high)
            t = wp.max(t, leave)
        if wp.static(mode == "count"):
            counts[i] = wp.int64(n)
        if wp.static(mode == "integral"):
            integral[i] = wp.vec2d(active, total)
            work[i] = wp.vec2l(steps, single)

    return trace


_count = _make_trace("count")
_fill = _make_trace("fill")
_integrate = _make_trace("integral")


def _check_rays(index, starts, ends):
    device = index.field.rows.device
    for a in (starts, ends):
        if not isinstance(a, wp.array) or a.ndim != 1 or a.dtype != wp.vec3d or a.device != device:
            raise ValueError("ray endpoints must be 1D vec3d arrays on the material device")
        _check_strides(a.shape, a.dtype, a.strides)
    if len(starts) != len(ends):
        raise ValueError("expected a matching start and end for each ray")
    return device


def trace_material(index, starts, ends):
    """Store the material row and length of each active span for repeated projection.

    A voxel p occupies [p,p+1) on each axis. Supply finite segment endpoints
    in voxel units. The segment is clipped to the signed int32 lattice.
    Zero-length, nonfinite and disjoint rays produce empty rows. Each row is ordered from start to end.
    The selected path and lengths are held fixed for material differentiation.
    """
    device = _check_rays(index, starts, ends)
    counts = wp.zeros(len(starts) + 1, wp.int64, device=device)
    paths = MaterialSegments()
    invalid = wp.zeros(1, int, device=device)
    total = 0
    if len(starts):
        wp.launch(
            _count,
            len(starts),
            [index, starts, ends, counts, paths, None, None, None, invalid],
            device=device,
            record_tape=False,
        )
        if invalid.numpy()[0]:
            raise ValueError("ray endpoints are too far apart to resolve lattice crossings")
        counts, total = _scan_total(counts)
    if total >= 2**31:
        raise ValueError("material spans exceed the signed Warp array capacity")
    paths.offsets = counts
    paths.rows = wp.empty(total, int, device=device)
    paths.lengths = wp.empty(total, wp.float64, device=device)
    if total:
        wp.launch(
            _fill,
            len(starts),
            [index, starts, ends, None, paths, None, None, None, invalid],
            device=device,
            record_tape=False,
        )
    return paths


@wp.func
def material_optical_depth(paths: MaterialSegments, ray: int, density: wp.array[wp.float64]):
    """Integrate a learned scalar density on the saved active spans of one ray."""
    depth = wp.float64(0)
    for j in range(int(paths.offsets[ray]), int(paths.offsets[ray + 1])):
        depth += paths.lengths[j] * density[paths.rows[j]]
    return depth


def material_projection(index, starts, ends, density):
    """Return (occupied length, integrated density) and (DDA steps, voxel steps) per ray."""
    device = _check_rays(index, starts, ends)
    if (
        not isinstance(density, wp.array)
        or density.shape != (index.field.material_count,)
        or density.dtype != wp.float64
        or density.device != device
    ):
        raise ValueError("expected one double-precision density per material on the ray device")
    _check_strides(density.shape, density.dtype, density.strides)
    out = wp.zeros(len(starts), wp.vec2d, device=device)
    work = wp.zeros(len(starts), wp.vec2l, device=device)
    if len(starts):
        invalid = wp.zeros(1, int, device=device)
        wp.launch(
            _integrate,
            len(starts),
            [index, starts, ends, None, MaterialSegments(), density, out, work, invalid],
            device=device,
            record_tape=False,
        )
        if invalid.numpy()[0]:
            raise ValueError("ray endpoints are too far apart to resolve lattice crossings")
    return out, work


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    dev = parser.parse_args().device
    origin = wp.zeros(1, wp.vec3i, device=dev)
    empty = wp.empty(0, wp.vec3i, device=dev)
    unused = (empty, wp.empty(0, wp.vec2i, device=dev))
    coarse = (origin, wp.array([[1, 1]], wp.vec2i, device=dev))
    cavity = (origin, wp.array([[0, 0]], wp.vec2i, device=dev))
    field = app.tiled_material((coarse, cavity, unused), sv.build_blocks(empty), wp.empty(0, int, device=dev), 2)
    start = wp.array([[-1, 0.5, 0.5]], wp.vec3d, device=dev)
    end = wp.array([[4097, 0.5, 0.5]], wp.vec3d, device=dev)
    density = wp.array([0.0, 0.002], wp.float64, device=dev)
    projection, work = material_projection(prepare_traversal(field), start, end, density)
    print("Occupied voxel lengths and optical depth", projection.numpy()[0])
    print("Hierarchical and finest-level steps", work.numpy()[0])


if __name__ == "__main__":
    main()
