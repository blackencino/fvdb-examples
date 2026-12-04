# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Value blocks, external feature indices, and trilinear interpolation in voxel units."""

import math
import operator
from typing import Any

import warp as wp

from warp_spvol._src.grid import (
    _OUTSIDE_LATTICE,
    Grid,
    _as_blocks,
    _corner_address,
    rank_from_address,
    slot_coord,
    voxel_address,
    voxel_index,
)

from ._array import _check_strides


@wp.struct
class ValueField:
    """Scalar payload in dense 8³ leaf blocks with optional signed background tiles."""

    grid: Grid
    values: wp.array[wp.float32]
    background: wp.float32
    tile_signs: wp.array[wp.int8]
    _negative_slots: wp.array[wp.uint32]
    tile_origin: wp.vec3i
    tile_shape: wp.vec3i


@wp.struct
class IndexMap:
    """Map active ranks and background to caller-owned rows of external features."""

    grid: Grid
    active_rows: wp.array[wp.int32]
    background_row: wp.int32
    feature_count: wp.int32


@wp.kernel
def _validate_signs(signs: wp.array[wp.int8], invalid: wp.array[int]):
    sign = signs[wp.tid()]
    if sign != wp.int8(-1) and sign != wp.int8(1):
        wp.atomic_or(invalid, 0, 1)


def value_field(
    grid: Grid,
    values: wp.array,
    background: float = 0.0,
    *,
    tile_signs: wp.array | None = None,
    tile_origin=(0, 0, 0),
    tile_shape=(0, 0, 0),
) -> ValueField:
    """Attach one float32 per leaf slot and an exterior background to a topology.

    The payload is borrowed and may be updated independently of the topology.
    Both missing leaves and inactive slots return the background. For a narrow
    band SDF, pass a flat int8 array of signs (+1 or -1), z fastest, with origin
    and shape in leaf coordinates. Within that box inactive samples return the
    local sign times the absolute background value. Bounds outside the box use
    the exterior background.
    """
    device = grid.leaf_coords.device
    if (
        not isinstance(values, wp.array)
        or values.device != device
        or values.dtype != wp.float32
        or values.shape != (len(grid.leaf_coords) * 512,)
    ):
        raise ValueError("expected 512 float32 values per leaf in one flat array on the grid device")
    _check_strides(values.shape, values.dtype, values.strides)
    origin = tuple(operator.index(i) for i in tile_origin)
    shape = tuple(operator.index(i) for i in tile_shape)
    if (
        len(origin) != 3
        or len(shape) != 3
        or any(
            n < 0 or o < -268435456 or o > 268435455 or o + n > 268435456 for o, n in zip(origin, shape, strict=True)
        )
    ):
        raise ValueError("tile_origin and tile_shape must specify a valid 3D leaf box")
    count = math.prod(shape)
    if count > 2**31 - 1:
        raise ValueError("tile sign array exceeds signed 32-bit addressing")
    if tile_signs is None:
        if count:
            raise ValueError("a nonempty tile box requires tile_signs")
        tile_signs = wp.empty(0, wp.int8, device=device)
    if (
        not isinstance(tile_signs, wp.array)
        or tile_signs.dtype != wp.int8
        or tile_signs.device != device
        or tile_signs.shape != (count,)
    ):
        raise ValueError("expected one int8 sign per tile in a flat array on the grid device")
    _check_strides(tile_signs.shape, tile_signs.dtype, tile_signs.strides)
    if count:
        invalid = wp.zeros(1, int, device=device)
        wp.launch(_validate_signs, count, [tile_signs, invalid], device=device)
        if invalid.numpy()[0]:
            raise ValueError("tile_signs entries must be -1 or +1")
    field = ValueField()
    field.grid, field.values, field.background = grid, values, float(background)
    field.tile_signs = tile_signs
    field._negative_slots = wp.empty(0, wp.uint32, device=device)
    field.tile_origin, field.tile_shape = wp.vec3i(*origin), wp.vec3i(*shape)
    return field


@wp.kernel
def _row_limits(rows: wp.array[int], limits: wp.array[int]):
    row = rows[wp.tid()]
    if row < 0:
        wp.atomic_or(limits, 0, 1)
    wp.atomic_max(limits, 1, row)


def index_map(grid: Grid, background_row: int, active_rows: wp.array | None = None) -> IndexMap:
    """Bind a grid to external feature row indices, including a caller-chosen background.

    Args:
        grid: Spatial topology.
        background_row: Nonnegative row for every missing voxel. This may alias an active row.
        active_rows: Optional flat int32 array on the grid device, one nonnegative row
            per active rank. Omitting it maps ranks directly to rows 0 through active_count-1.
            The array is retained and must stay unchanged after construction.

    The minimum required leading dimension of a feature array is returned as
    feature_count. Aliased rows share both the value and the gradient in that array.
    """
    background_row = operator.index(background_row)
    if not 0 <= background_row < 2**31 - 1:
        raise ValueError("background_row must index a Warp array")
    device = grid.leaf_coords.device
    view = IndexMap()
    view.grid, view.background_row = grid, background_row
    count = grid.active_count
    if active_rows is None:
        view.active_rows = wp.empty(0, dtype=int, device=device)
        view.feature_count = max(count, background_row + 1)
    else:
        if (
            not isinstance(active_rows, wp.array)
            or active_rows.dtype != wp.int32
            or active_rows.device != device
            or active_rows.shape != (count,)
        ):
            raise ValueError("expected one int32 feature row per active voxel on the grid device")
        _check_strides(active_rows.shape, active_rows.dtype, active_rows.strides)
        view.active_rows = active_rows
        largest = background_row
        if count:
            limits = wp.zeros(2, int, device=device)
            wp.launch(_row_limits, count, [active_rows, limits], device=device)
            negative, highest = (int(i) for i in limits.numpy())
            if negative or highest == 2**31 - 1:
                raise ValueError("active_rows must contain valid nonnegative Warp array indices")
            largest = max(largest, highest)
        view.feature_count = largest + 1
    return view


@wp.func
def row_from_rank(view: IndexMap, rank: int) -> int:
    """Return the external row for an active rank, or the background row for any invalid rank."""
    if wp.uint32(rank) >= wp.uint32(view.grid.active_count):
        return view.background_row
    if view.active_rows.shape[0] == 0:
        return rank
    return view.active_rows[rank]


@wp.func
def feature_row(view: IndexMap, p: wp.vec3i) -> int:
    """Resolve integer voxel coordinates to an external feature row."""
    return row_from_rank(view, voxel_index(view.grid, p))


@wp.func
def _background_at(p: wp.vec3i, exterior: float, signs: wp.array[wp.int8], origin: wp.vec3i, shape: wp.vec3i):
    if signs.shape[0] != 0:
        tile = wp.vec3i(p[0] >> 3, p[1] >> 3, p[2] >> 3) - origin
        if wp.min(tile) >= 0 and tile[0] < shape[0] and tile[1] < shape[1] and tile[2] < shape[2]:
            return wp.abs(exterior) * float(signs[(tile[0] * shape[1] + tile[1]) * shape[2] + tile[2]])
    return exterior


@wp.func
def _inactive_value(field: Any, p: wp.vec3i, slot: int):
    if slot == _OUTSIDE_LATTICE:
        return field.background
    # A value field and its quantized representation share exactly this background.
    if field._negative_slots.shape[0] and slot >= 0:
        negative = (field._negative_slots[slot >> 5] >> wp.uint32(slot & 31)) & wp.uint32(1)
        return -wp.abs(field.background) if negative else wp.abs(field.background)
    return _background_at(p, field.background, field.tile_signs, field.tile_origin, field.tile_shape)


@wp.func
def background_value(field: ValueField, p: wp.vec3i) -> float:
    """Return the background at an inactive voxel, or its tile background at an active voxel."""
    slot = int(-1)
    if field._negative_slots.shape[0]:
        addr = voxel_address(field.grid, p)
        if rank_from_address(field.grid, addr) < 0:
            slot = addr
    return _inactive_value(field, p, slot)


@wp.func
def _read_slot(field: ValueField, p: wp.vec3i, slot: int):
    if rank_from_address(field.grid, slot) >= 0:
        return field.values[slot]
    return _inactive_value(field, p, slot)


@wp.func
def read_value(field: ValueField, p: wp.vec3i) -> float:
    """Read an active float value or the background at integer voxel coordinates."""
    return _read_slot(field, p, voxel_address(field.grid, p))


def _field_like(field, grid, values):
    result = ValueField()
    result.grid = grid
    result.values = values
    result.background = field.background
    result.tile_signs = field.tile_signs
    # These bits are indexed in source leaf-slot order. Resampled destinations
    # are fully active and only need the sign table for missing leaves.
    if grid is field.grid:
        result._negative_slots = field._negative_slots
    else:
        result._negative_slots = wp.empty(0, wp.uint32, device=values.device)
    result.tile_origin = field.tile_origin
    result.tile_shape = field.tile_shape
    return result


@wp.kernel
def _sample_blocks(source: ValueField, grid: Grid, same_order: bool, out: wp.array[float]):
    i = wp.tid()
    p = slot_coord(grid.leaf_coords[i >> 9], i)
    if same_order:
        out[i] = _read_slot(source, p, i)
    else:
        out[i] = read_value(source, p)


def _resample_blocks(field, grid):
    values = wp.empty(grid.active_count, float, device=field.values.device, requires_grad=field.values.requires_grad)
    if len(values):
        same_order = grid.leaf_coords is field.grid.leaf_coords
        wp.launch(_sample_blocks, len(values), [field, grid, same_order], [values], device=values.device)
    return _field_like(field, grid, values)


def materialize_blocks(field: ValueField) -> ValueField:
    """Make every voxel in each allocated leaf active, retaining its scalar value.

    Existing active values keep their gradients. Newly active samples take the
    signed background at that position. The directory and the missing-leaf
    backgrounds are shared. A fully active field is returned directly. Caller
    code that uses compact ranks must use the ranks of the returned grid.
    """
    if not len(field.grid.masks):
        return field
    return _resample_blocks(field, _as_blocks(field.grid))


@wp.func
def _in_lattice(x: wp.vec3):
    # A float32 immediately below INT_MIN or at/above 2**31 is at least one
    # whole voxel outside. Check before converting: the cast overflows there.
    for axis in range(wp.static(3)):
        if not (-2147483648.0 <= x[axis] and x[axis] < 2147483648.0):
            return False
    return True


@wp.func
def _interior_cell(p: wp.vec3i):
    # The eight corners then have one leaf coordinate and one tile background.
    return (p[0] & 7) < 7 and (p[1] & 7) < 7 and (p[2] & 7) < 7


@wp.func
def _cell_origin(x: wp.vec3):
    return wp.vec3i(int(wp.floor(x[0])), int(wp.floor(x[1])), int(wp.floor(x[2])))


_Corners = wp.types.vector(8, wp.float32)
_CornersD = wp.types.vector(8, wp.float64)


@wp.func
def _blend(a: float, b: float, t: float) -> float:
    # A difference gives a constant field an exactly zero position adjoint.
    # Evaluating from the nearer endpoint keeps exact endpoint samples exact.
    delta = b - a
    if wp.isfinite(delta):
        return wp.where(t < 0.5, a + t * delta, b - (1.0 - t) * delta)
    if wp.isfinite(a) and wp.isfinite(b):
        # Opposite finite float32 endpoints can overflow their difference.
        wide_delta = wp.float64(b) - wp.float64(a)
        if t < 0.5:
            return float(wp.float64(a) + wp.float64(t) * wide_delta)
        return float(wp.float64(b) - (wp.float64(1) - wp.float64(t)) * wide_delta)
    if t == 0.0:
        return a
    if t == 1.0:
        return b
    return (1.0 - t) * a + t * b


@wp.func
def _blend(a: Any, b: Any, t: wp.float64) -> wp.float64:
    # A finite endpoint is still defined beside an infinite or NaN neighbor.
    lo, hi = wp.float64(a), wp.float64(b)
    if t == wp.float64(0) and not wp.isfinite(hi):
        return lo
    if t == wp.float64(1) and not wp.isfinite(lo):
        return hi
    return wp.lerp(lo, hi, t)


@wp.func
def _trilinear(v: Any, frac: Any):
    lo = _blend(_blend(v[0], v[1], frac[2]), _blend(v[2], v[3], frac[2]), frac[1])
    hi = _blend(_blend(v[4], v[5], frac[2]), _blend(v[6], v[7], frac[2]), frac[1])
    return _blend(lo, hi, frac[0])


@wp.func
def _value_corners(field: ValueField, base: wp.vec3i, slot: int):
    corners = _Corners()
    for k in range(wp.static(8)):
        d = wp.vec3i(k >> 2, (k >> 1) & 1, k & 1)
        corners[k] = _read_slot(field, base + d, _corner_address(field.grid, base, slot, d))
    return corners


@wp.func
def _read_extended(field: ValueField, p: wp.vec3l):
    if wp.min(p) < wp.int64(-2147483648) or wp.max(p) > wp.int64(2147483647):
        return field.background
    return read_value(field, wp.vec3i(p))


@wp.func
def _cell_floor(p: wp.vec3d):
    return wp.vec3l(wp.int64(wp.floor(p[0])), wp.int64(wp.floor(p[1])), wp.int64(wp.floor(p[2])))


@wp.func
def _cell_samples(field: ValueField, p: wp.vec3i, frac: Any):
    slot = voxel_address(field.grid, p)
    if slot < 0 and _interior_cell(p):
        return _Corners(_inactive_value(field, p, -1)), frac, True
    return _value_corners(field, p, slot), frac, False


@wp.func
def _outside_linear_support(p: wp.vec3d):
    return not wp.isfinite(p) or wp.min(p) < wp.float64(-2147483649) or wp.max(p) >= wp.float64(2147483648)


@wp.func
def _outside_cubic_support(p: wp.vec3d):
    # A four-point stencil reaches floor(p) - 1 through floor(p) + 2.
    return not wp.isfinite(p) or wp.min(p) <= wp.float64(-2147483650) or wp.max(p) >= wp.float64(2147483649)


@wp.func
def _cell_in_lattice(base: wp.vec3l):
    return wp.min(base) >= wp.int64(-2147483648) and wp.max(base) < wp.int64(2147483647)


@wp.func
def _cell_samples(field: ValueField, p: wp.vec3d):
    if _outside_linear_support(p):
        return _Corners(field.background), wp.vec3d(), True
    base = _cell_floor(p)
    frac = p - wp.vec3d(base)
    if _cell_in_lattice(base):
        return _cell_samples(field, wp.vec3i(base), frac)
    corners = _Corners()
    for k in range(wp.static(8)):
        d = wp.vec3i(k >> 2, (k >> 1) & 1, k & 1)
        corners[k] = _read_extended(field, base + wp.vec3l(d))
    return corners, frac, False


@wp.func
def _cell_samples(field: ValueField, p: wp.vec3):
    if not _in_lattice(p):
        return _Corners(field.background), wp.vec3(), True
    base = _cell_origin(p)
    return _cell_samples(field, base, p - wp.vec3(base))


@wp.func
def _sample_linear(field: ValueField, p: Any):
    corners, frac, uniform = _cell_samples(field, p)
    if uniform:
        return corners[0]
    return float(_trilinear(corners, frac))


@wp.func
def sample_value(field: ValueField, p: wp.vec3d) -> float:
    """Interpolate using a double voxel position, retaining the fraction throughout the int32 lattice."""
    return _sample_linear(field, p)


@wp.func
def sample_value(field: ValueField, x: wp.vec3) -> float:
    """Trilinearly interpolate a scalar field in voxel-center index coordinates."""
    return _sample_linear(field, x)


@wp.func
def _bilinear(a: wp.float64, b: wp.float64, c: wp.float64, d: wp.float64, u: wp.float64, v: wp.float64):
    return wp.lerp(wp.lerp(a, b, v), wp.lerp(c, d, v), u)


@wp.func
def _cell_gradient(v: _CornersD, q: wp.vec3d):
    # Differentiate each edge before interpolation. Subtracting two interpolated
    # faces can erase a small slope when the faces share a large corner value.
    x, y, z = q[0], q[1], q[2]
    return wp.vec3d(
        _bilinear(v[4] - v[0], v[5] - v[1], v[6] - v[2], v[7] - v[3], y, z),
        _bilinear(v[2] - v[0], v[3] - v[1], v[6] - v[4], v[7] - v[5], x, z),
        _bilinear(v[1] - v[0], v[3] - v[2], v[5] - v[4], v[7] - v[6], x, y),
    )


@wp.func
def sample_value_with_grad(field: ValueField, p: Any):
    """Return the float32 trilinear value and its float64 spatial gradient in voxel units.

    A vec3 or vec3d position uses the cell starting at floor(p), including at
    integer knots. Coordinates outside the interpolation support return the
    exterior value and zero gradient. The gradient assumes finite corners.
    Tape differentiates a loss on either output into the stored values and
    the position on the chosen cell, with fixed topology and background signs.
    The gradient output interpolates corner differences in float64. Opposing
    edge slopes can cancel. The position adjoint of the scalar output can
    separately lose small differences between large rounded face values.
    """
    corners, frac, uniform = _cell_samples(field, p)
    if uniform:
        return corners[0], wp.vec3d(0.0)
    # Keep the scalar sampler's endpoint and overflow handling. Differences of
    # finite float32 corners can exceed the float32 range in the spatial slope.
    return float(_trilinear(corners, frac)), _cell_gradient(_CornersD(corners), wp.vec3d(frac))


_sample_linear_wide = sample_value


@wp.func
def _external_value(values: wp.array[float], indices: int, row: int):
    return values[row]


@wp.func
def _external_value(values: wp.array[float], indices: wp.array[int], row: int):
    return values[indices[row]]


@wp.func
def _external_value(values: wp.array2d[float], indices: wp.array[wp.vec2i], row: int):
    ij = indices[row]
    return values[ij[0], ij[1]]


@wp.func
def _external_value(values: wp.array3d[float], indices: wp.array[wp.vec3i], row: int):
    ijk = indices[row]
    return values[ijk[0], ijk[1], ijk[2]]


@wp.func
def _external_value(values: wp.array4d[float], indices: wp.array[wp.vec4i], row: int):
    ijkl = indices[row]
    return values[ijkl[0], ijkl[1], ijkl[2], ijkl[3]]


@wp.func
def _sample_external_cell(view: IndexMap, indices: Any, values: Any, base: wp.vec3i, frac: Any):
    slot = voxel_address(view.grid, base)
    if slot < 0 and _interior_cell(base):
        return _external_value(values, indices, view.background_row)
    corners = _Corners()
    for k in range(wp.static(8)):
        d = wp.vec3i(k >> 2, (k >> 1) & 1, k & 1)
        rank = rank_from_address(view.grid, _corner_address(view.grid, base, slot, d))
        corners[k] = _external_value(values, indices, row_from_rank(view, rank))
    return float(_trilinear(corners, frac))


@wp.func
def _sample_external(view: IndexMap, indices: Any, values: Any, x: wp.vec3):
    if not _in_lattice(x):
        return _external_value(values, indices, view.background_row)
    base = _cell_origin(x)
    return _sample_external_cell(view, indices, values, base, x - wp.vec3(base))


@wp.func
def _sample_external(view: IndexMap, indices: Any, values: Any, x: wp.vec3d):
    if _outside_linear_support(x):
        return _external_value(values, indices, view.background_row)
    base = _cell_floor(x)
    frac = x - wp.vec3d(base)
    if _cell_in_lattice(base):
        return _sample_external_cell(view, indices, values, wp.vec3i(base), frac)
    # A corner can lie just beyond either signed limit. Keep its coordinate wide until checked.
    corners = _Corners()
    for k in range(wp.static(8)):
        q = base + wp.vec3l(wp.vec3i(k >> 2, (k >> 1) & 1, k & 1))
        row = view.background_row
        if wp.min(q) >= wp.int64(-2147483648) and wp.max(q) <= wp.int64(2147483647):
            row = feature_row(view, wp.vec3i(q))
        corners[k] = _external_value(values, indices, row)
    return float(_trilinear(corners, frac))


@wp.func
def sample_indexed(view: IndexMap, values: wp.array[float], x: Any) -> float:
    """Interpolate external scalars at a vec3 or vec3d voxel position.

    values must contain at least view.feature_count entries. The overload taking
    an index array resolves the row, including the background row, to tensor coordinates.
    The position adjoint can lose small differences between large interpolated faces.
    """
    return _sample_external(view, 0, values, x)


@wp.func
def sample_indexed(view: IndexMap, indices: wp.array[Any], values: Any, x: Any) -> float:
    """Interpolate a float32 tensor addressed by int, vec2i, vec3i, or vec4i coordinates.

    indices must contain a valid tensor coordinate for every feature row. All arrays
    must share the same device. Values and the vec3 or vec3d position can receive
    derivatives. Multiple rows may refer to the same tensor element.
    The position adjoint can lose small differences between large interpolated faces.
    """
    return _sample_external(view, indices, values, x)


@wp.func
def sample_indexed_2d(view: IndexMap, indices: wp.array[wp.vec2i], values: wp.array2d[float], x: Any) -> float:
    """Interpolate external scalars addressed by (row, column) pairs via sample_indexed."""
    return sample_indexed(view, indices, values, x)
