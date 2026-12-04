# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Boolean composition of aligned narrow bands, including their inactive interiors."""

import math

import warp as wp

from ._array import _box_coord
from .field import ValueField, background_value, value_field
from .grid import _box_leaves, _combine_coords, build_blocks
from .operators import _BOOLEANS, _boolean, _csg_values


@wp.kernel(enable_backward=False)
def _signs(a: ValueField, b: ValueField, op: int, origin: wp.vec3i, shape: wp.vec3i, out: wp.array[wp.int8]):
    i = wp.tid()
    p = _box_coord(origin, shape, i) * 8
    inside = _boolean(background_value(a, p), background_value(b, p), op) < 0.0
    out[i] = wp.int8(wp.where(inside, -1, 1))


@wp.kernel(enable_backward=False)
def _outside_interiors(field: ValueField, origin: wp.vec3i, shape: wp.vec3i, flags: wp.array[int]):
    i = wp.tid()
    if field.tile_signs[i] < wp.int8(0):
        p = _box_coord(field.tile_origin, field.tile_shape, i) - origin
        if wp.min(p) < 0 or p[0] >= shape[0] or p[1] >= shape[1] or p[2] >= shape[2]:
            flags[i] = 1


def _sign_box(a, b, op):
    """Choose the sign-table extent and any operand whose remaining interior needs explicit blocks."""
    if op == 2 or not len(b.tile_signs):
        field = a if op != 1 else b
        return tuple(field.tile_origin), tuple(field.tile_shape), None
    if not len(a.tile_signs):
        field = b if op == 0 else a
        return tuple(field.tile_origin), tuple(field.tile_shape), None

    lower, upper = (min, max) if op == 0 else (max, min)
    lo = tuple(lower(x, y) for x, y in zip(a.tile_origin, b.tile_origin, strict=True))
    hi = tuple(
        upper(x + nx, y + ny)
        for x, nx, y, ny in zip(a.tile_origin, a.tile_shape, b.tile_origin, b.tile_shape, strict=True)
    )
    shape = tuple(max(0, end - start) for start, end in zip(lo, hi, strict=True))
    if op == 0:
        # A distant component must not force a sign byte for every intervening leaf.
        # Keeping the larger table plus 512 floats per tile of the smaller one
        # bounds the alternate representation. Only its negative tiles need storage.
        anchor, other = sorted((a, b), key=lambda f: len(f.tile_signs), reverse=True)
        if math.prod(shape) > min(2**31 - 1, len(anchor.tile_signs) + 2048 * len(other.tile_signs)):
            return tuple(anchor.tile_origin), tuple(anchor.tile_shape), other
    return lo, shape, None


def csg_field(a: ValueField, b: ValueField, operation: str) -> ValueField:
    """Compose two negative-inside signed fields on the same voxel lattice.

    The returned field uses A's layout. It covers both input bands and retains
    the Boolean sign of the inactive interior, so it can feed a further Boolean,
    a ray query, or band rebuilding directly. Distances are clipped to the
    narrower positive exterior background. Boolean arithmetic preserves the
    zero set; use reinitialize_sdf when distance magnitude is needed.

    Use csg to specify destination blocks or resample a rigidly transformed
    operand. This function builds a new topology even if the inputs share one.
    """
    if operation not in _BOOLEANS:
        raise ValueError(f"operation must be one of {_BOOLEANS}")
    device = a.values.device
    if b.values.device != device:
        raise ValueError("both input fields must be on the same device")
    if any(not math.isfinite(f.background) or f.background <= 0 for f in (a, b)):
        raise ValueError("signed field backgrounds must be positive and finite")
    width = min(a.background, b.background)
    op = _BOOLEANS.index(operation)
    origin, shape, other = _sign_box(a, b, op)
    coords = _combine_coords(a.grid.leaf_coords, b.grid.leaf_coords)
    if other is not None:
        if len(other.tile_signs) == 2**31 - 1:
            raise ValueError("interior tile scan exceeds signed 32-bit addressing")
        flags = wp.zeros(len(other.tile_signs) + 1, int, device=device)
        wp.launch(
            _outside_interiors,
            len(other.tile_signs),
            [other, wp.vec3i(origin), wp.vec3i(shape), flags],
            device=device,
            record_tape=False,
        )
        extra = _box_leaves(other.tile_origin, other.tile_shape, flags)
        coords = _combine_coords(coords, extra)
    grid = build_blocks(coords, layout="tree" if a.grid.directory.tree else "hash")
    values = _csg_values(a, b, grid, op, None, width)
    signs = wp.empty(math.prod(shape), wp.int8, device=device)
    if len(signs):
        wp.launch(
            _signs, len(signs), [a, b, op, wp.vec3i(origin), wp.vec3i(shape), signs], device=device, record_tape=False
        )
    return value_field(grid, values, width, tile_origin=origin, tile_shape=shape, tile_signs=signs)
