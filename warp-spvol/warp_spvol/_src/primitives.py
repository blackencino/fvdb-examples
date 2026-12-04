# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Analytic level sets on the integer voxel lattice."""

import math

import warp as wp

from ._array import _box_coord, _float_at_precision
from .field import ValueField, value_field
from .grid import _box_leaves, build_blocks, slot_coord


@wp.func
def _distance(p: wp.vec3d, major: wp.float64, minor: wp.float64):
    if major == wp.float64(0):
        return wp.length(p) - minor
    radial = wp.length(wp.vec2d(p[0], p[2])) - major
    return wp.length(wp.vec2d(radial, p[1])) - minor


@wp.kernel(enable_backward=False)
def _classify(
    origin: wp.vec3i,
    shape: wp.vec3i,
    center: wp.vec3d,
    major: wp.float64,
    minor: wp.float64,
    limit: wp.float64,
    signs: wp.array[wp.int8],
    flags: wp.array[int],
):
    i = wp.tid()
    leaf = _box_coord(origin, shape, i)
    p = wp.vec3d(leaf * 8) + wp.vec3d(wp.float64(3.5)) - center
    d = _distance(p, major, minor)
    signs[i] = wp.int8(wp.where(d < wp.float64(0), -1, 1))
    flags[i] = int(wp.abs(d) <= limit)


@wp.kernel(enable_backward=False)
def _fill(
    coords: wp.array[wp.vec3i],
    center: wp.vec3d,
    major: wp.float64,
    minor: wp.float64,
    width: wp.float64,
    values: wp.array[float],
):
    i = wp.tid()
    p = wp.vec3d(slot_coord(coords[i >> 9], i)) - center
    values[i] = float(wp.clamp(_distance(p, major, minor), -width, width))


def _level_set(major, minor, center, half_width, layout, device):
    width = _float_at_precision(half_width, wp.float32)
    if not (0 < width < math.inf):
        raise ValueError("half_width must be positive and finite in float32")
    center = tuple(float(x) for x in center)
    if len(center) != 3 or not all(math.isfinite(x) for x in center):
        raise ValueError("center must contain three finite coordinates")
    if layout not in ("tree", "hash"):
        raise ValueError("layout must be 'tree' or 'hash'")
    device = wp.get_device(device)
    if minor < 1.5:
        grid = build_blocks(wp.empty(0, wp.vec3i, device=device), layout)
        return value_field(grid, wp.empty(0, float, device=device), width)

    # Both distances are 1-Lipschitz. A leaf center is at most 3.5*sqrt(3)
    # from any of its samples. Retain all corners of crossing cubes even for
    # subvoxel bands. The farthest corner is at most one cube diagonal away.
    pad = max(width, math.sqrt(3.0))
    xz = major + minor + pad
    extent = (xz, minor + pad, xz)
    lo, hi = [], []
    for c, r in zip(center, extent, strict=True):
        if not (-(2**31) <= c - r and c + r <= 2**31 - 1):
            raise ValueError("primitive support exceeds signed 32-bit voxel coordinates")
        lo.append(math.ceil(c - r) // 8)
        hi.append(math.floor(c + r) // 8)
    dims = tuple(b - a + 1 for a, b in zip(lo, hi, strict=True))
    n = math.prod(dims)
    if n >= 2**31 - 1:
        raise ValueError("primitive tile scan exceeds signed 32-bit addressing")
    origin, shape = wp.vec3i(*lo), wp.vec3i(*dims)
    center = wp.vec3d(*center)
    signs = wp.empty(n, wp.int8, device=device)
    flags = wp.zeros(n + 1, int, device=device)
    limit = pad + 3.5 * math.sqrt(3.0)
    wp.launch(
        _classify, n, [origin, shape, center, major, minor, limit, signs, flags], device=device, record_tape=False
    )
    leaves = _box_leaves(origin, shape, flags)
    grid = build_blocks(leaves, layout)
    values = wp.empty(grid.active_count, float, device=device)
    if len(values):
        wp.launch(_fill, len(values), [leaves, center, major, minor, width, values], device=device, record_tape=False)
    return value_field(grid, values, width, tile_origin=lo, tile_shape=dims, tile_signs=signs)


def level_set_sphere(
    radius: float, center=(0.0, 0.0, 0.0), half_width: float = 3.0, *, layout: str = "tree", device=None
) -> ValueField:
    """Build a negative-inside sphere, with center, radius and half-width in voxels.

    As in NanoVDB's primitive builder, a radius below 1.5 voxels produces an
    empty field. As in `mesh_to_sdf`, the stored 8³ blocks are fully active and contain distances clipped to the band.
    Missing blocks use a negative interior or positive exterior background.
    The predicate `abs(value) < field.background` selects the unsaturated
    float32 samples. Rounding can put a mathematical interior sample exactly
    on the stored band boundary.
    """
    radius = float(radius)
    if not (0 < radius < math.inf):
        raise ValueError("radius must be positive and finite")
    return _level_set(0.0, radius, center, half_width, layout, device)


def level_set_torus(
    major_radius: float,
    minor_radius: float,
    center=(0.0, 0.0, 0.0),
    half_width: float = 3.0,
    *,
    layout: str = "tree",
    device=None,
) -> ValueField:
    """Build a negative-inside ring torus around the y axis in voxel units.

    The major radius runs from the center to the tube axis in the xz plane.
    The minor radius of the tube must be smaller than the major radius. A
    minor radius below 1.5 voxels produces an empty field. Blocks, distance
    truncation and signed background follow `level_set_sphere`.
    """
    major, minor = float(major_radius), float(minor_radius)
    if not (0 < minor < major < math.inf):
        raise ValueError("torus radii must be finite with 0 < minor_radius < major_radius")
    return _level_set(major, minor, center, half_width, layout, device)
