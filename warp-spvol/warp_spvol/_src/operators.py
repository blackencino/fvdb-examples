# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Boolean and morphological operations on negative-inside scalar fields."""

import math
import operator

import warp as wp

from warp_spvol._src.field import ValueField, _field_like, _read_extended, _sample_linear_wide, read_value
from warp_spvol._src.grid import Grid, _as_blocks, _unique_keys, build_blocks, slot_coord


@wp.func
def sdf_union(a: float, b: float):
    """Return the signed-field union at one point."""
    return wp.min(a, b)


@wp.func
def sdf_intersection(a: float, b: float):
    """Return the signed-field intersection at one point."""
    return wp.max(a, b)


@wp.func
def sdf_difference(a: float, b: float):
    """Return the signed-field difference A minus B at one point."""
    return wp.max(a, -b)


@wp.func
def sdf_shell(phi: float, inner: float, outer: float):
    """Return the field for the shell between two ordered levels of a signed field.

    The shell has negative interior for inner < phi < outer. Distances and
    offsets are in the input field's units.
    """
    return wp.max(phi - outer, inner - phi)


_BOOLEANS = ("union", "intersection", "difference")


@wp.func
def _boolean(a: float, b: float, op: int):
    if op == 0:
        return sdf_union(a, b)
    if op == 1:
        return sdf_intersection(a, b)
    return sdf_difference(a, b)


@wp.kernel
def _csg(
    a: ValueField,
    b: ValueField,
    target: Grid,
    op: int,
    has_transform: int,
    target_to_b: wp.transformd,
    half_width: float,
    values: wp.array[float],
):
    i = wp.tid()
    p = slot_coord(target.leaf_coords[i >> 9], i)
    x = read_value(a, p)
    y = float(0.0)
    if has_transform:
        y = _sample_linear_wide(b, wp.transform_point(target_to_b, wp.vec3d(p)))
    else:
        y = read_value(b, p)
    v = _boolean(x, y, op)
    if half_width > 0.0:
        v = wp.clamp(v, -half_width, half_width)
    values[i] = v


def _check_target(grid, device):
    if grid.leaf_coords.device != device:
        raise ValueError("destination and source grids must be on the same device")
    if grid.active_count != 512 * len(grid.leaf_coords):
        raise ValueError("the destination must consist of fully active 8x8x8 blocks")


def csg(a: ValueField, b: ValueField, grid: Grid, operation: str, *, target_to_b=None) -> wp.array:
    """Evaluate a Boolean operation on the supplied output blocks.

    The returned float32 array uses the destination's dense leaf order. Supply blocks
    covering the desired result, including any disjoint component. The caller can
    attach an output background with `value_field`. Inputs use index-space units.
    An optional rigid Warp transform maps destination samples into B's index space.
    Its samples then use trilinear interpolation. The result preserves the Boolean
    zero set and may need distance reinitialization before distance-dependent work.

    Args:
        a: First negative-inside value field.
        b: Second negative-inside value field.
        grid: Fully active destination blocks on the same device.
        operation: One of `"union"`, `"intersection"`, or `"difference"` (A minus B).
        target_to_b: Optional `wp.transform` or `wp.transformd` in voxel coordinates.
    """
    device = a.values.device
    _check_target(grid, device)
    if b.values.device != device:
        raise ValueError("both input fields must be on the same device")
    if operation not in _BOOLEANS:
        raise ValueError(f"operation must be one of {_BOOLEANS}")
    if target_to_b is not None and not isinstance(target_to_b, (wp.transform, wp.transformd)):
        raise TypeError("target_to_b must be a wp.transform or wp.transformd")
    return _csg_values(a, b, grid, _BOOLEANS.index(operation), target_to_b, 0.0)


def _csg_values(a, b, grid, op, target_to_b, half_width):
    device = grid.leaf_coords.device
    values = wp.empty(
        grid.active_count, float, device=device, requires_grad=a.values.requires_grad or b.values.requires_grad
    )
    if len(values):
        wp.launch(
            _csg,
            len(values),
            [
                a,
                b,
                grid,
                op,
                int(target_to_b is not None),
                wp.transformd(*target_to_b) if target_to_b is not None else wp.transformd(0, 0, 0, 0, 0, 0, 1),
                half_width,
            ],
            [values],
            device=device,
        )
    return values


@wp.kernel
def _neighboring_leaves(coords: wp.array[wp.vec3i], radius: int, out: wp.array[wp.vec3i]):
    leaf, j = wp.tid()
    n = 2 * radius + 1
    q = wp.vec3i(j // (n * n), (j // n) % n, j % n) - wp.vec3i(radius)
    p = coords[leaf] + q
    for k in range(wp.static(3)):
        p[k] = wp.clamp(p[k], -268435456, 268435455)
    out[leaf * n * n * n + j] = p


def _padded_coords(coords, radius):
    n = (2 * radius + 1) ** 3
    if len(coords) * n > 2**30:
        raise ValueError("expanded candidate block list exceeds the 32-bit topology limit")
    if radius == 0 or not len(coords):
        return coords
    candidates = wp.empty(len(coords) * n, wp.vec3i, device=coords.device)
    wp.launch(
        _neighboring_leaves, (len(coords), n), [coords, radius], [candidates], device=coords.device, record_tape=False
    )
    unique, _ = _unique_keys(candidates)
    return unique


@wp.kernel
def _filter_axis(
    source: ValueField,
    dest: Grid,
    axis: int,
    radius: int,
    minimum: int,
    winners: wp.array[wp.vec3l],
    out: wp.array[float],
):
    i = wp.tid()
    p = wp.vec3l(slot_coord(dest.leaf_coords[i >> 9], i))
    best = _read_extended(source, p)
    winner = wp.vec3l(p)
    for j in range(-radius, radius + 1):
        q = wp.vec3l(p)
        q[axis] += wp.int64(j)
        v = _read_extended(source, q)
        if (minimum and v < best) or (not minimum and v > best):
            best = v
            winner = q
    if winners.shape[0]:
        winners[i] = winner
    else:
        out[i] = best


@wp.kernel
def _filter_ball(
    source: ValueField, dest: Grid, radius: int, minimum: int, winners: wp.array[wp.vec3l], out: wp.array[float]
):
    i = wp.tid()
    p = wp.vec3l(slot_coord(dest.leaf_coords[i >> 9], i))
    best = _read_extended(source, p)
    winner = wp.vec3l(p)
    for x in range(-radius, radius + 1):
        for y in range(-radius, radius + 1):
            remaining = radius * radius - x * x - y * y
            if remaining >= 0:
                zmax = int(wp.sqrt(wp.float64(remaining)))
                for z in range(-zmax, zmax + 1):
                    q = p + wp.vec3l(wp.int64(x), wp.int64(y), wp.int64(z))
                    v = _read_extended(source, q)
                    if (minimum and v < best) or (not minimum and v > best):
                        best = v
                        winner = q
    if winners.shape[0]:
        winners[i] = winner
    else:
        out[i] = best


@wp.kernel
def _gather_extrema(source: ValueField, winners: wp.array[wp.vec3l], out: wp.array[float]):
    i = wp.tid()
    out[i] = _read_extended(source, winners[i])


def morphology(field: ValueField, operation: str, radius: int = 1, *, shape: str = "box", grid=None) -> ValueField:
    """Apply grayscale morphology to a negative-inside field on destination blocks.

    The box has Chebyshev radius `radius`; the ball contains all lattice offsets
    of Euclidean length at most `radius`. Dilation takes a minimum and erosion a
    maximum. Opening erodes then dilates; closing dilates then erodes. Intermediate
    blocks include the required neighborhood for exact results on the destination.
    The default destination fills all slots in each allocated input leaf.
    Outside that destination the returned field retains the input background tiles.
    Supply a larger destination grid to retain features moving into previously
    unallocated blocks. Radius is an integer number of voxels. The value gradient
    follows the selected extremum. Equal samples favor the center then the first
    offset visited by the filter.
    """
    choices = {"dilate": (1,), "erode": (0,), "open": (0, 1), "close": (1, 0)}
    if operation not in choices or shape not in ("box", "ball"):
        raise ValueError("expected dilate/erode/open/close and box/ball")
    radius = operator.index(radius)
    if radius < 0 or radius > 32767:
        raise ValueError("radius must be in [0, 32767] voxels")
    target = _as_blocks(field.grid) if grid is None else grid
    _check_target(target, field.values.device)
    stages = [(op, axis) for op in choices[operation] for axis in (range(3) if shape == "box" else (-1,))]
    padding = math.ceil(radius * len(choices[operation]) / 8)
    if radius == 0:
        stages = [(1, 0)]
    work = target
    if len(stages) > 1 and len(target.leaf_coords):
        work = build_blocks(
            _padded_coords(target.leaf_coords, padding), layout="tree" if target.directory.tree else "hash"
        )
    source = field
    for j, (minimum, axis) in enumerate(stages):
        dest = target if j + 1 == len(stages) else work
        out = wp.empty(dest.active_count, float, device=field.values.device, requires_grad=field.values.requires_grad)
        if len(out):
            winners = wp.empty(len(out) if out.requires_grad else 0, wp.vec3l, device=out.device)
            if axis >= 0:
                kernel, args = _filter_axis, [source, dest, axis, radius, minimum]
            else:
                kernel, args = _filter_ball, [source, dest, radius, minimum]
            wp.launch(kernel, len(out), args, [winners, out], device=out.device, record_tape=False)
            # The integer winner is locally constant. Retain it for the gather's
            # generated adjoint, so the backward pass does not replay the search.
            if out.requires_grad:
                wp.launch(_gather_extrema, len(out), [source, winners], [out], device=out.device)
        source = _field_like(field, dest, out)
    return source
