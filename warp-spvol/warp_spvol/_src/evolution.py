# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Index-space level-set evolution on resident value fields."""

import math
import operator

import warp as wp

from warp_spvol._src.field import (
    ValueField,
    _cell_floor,
    _field_like,
    _outside_cubic_support,
    _read_extended,
    _resample_blocks,
    _sample_linear_wide,
    background_value,
    materialize_blocks,
)
from warp_spvol._src.grid import Grid, _as_blocks, _box_leaves, _combine_coords, build_blocks, slot_coord, voxel_address
from warp_spvol._src.operators import (
    _check_target,
    _padded_coords,
)

from ._array import _box_coord, _select_coords


@wp.kernel
def _neighbors(grid: Grid, out: wp.array[int]):
    i = wp.tid()
    j = i % 27
    d = wp.vec3i(j // 9 - 1, (j // 3) % 3 - 1, j % 3 - 1)
    neighbor = grid.leaf_coords[i // 27] + d
    if wp.min(neighbor) < -268435456 or wp.max(neighbor) > 268435455:
        out[i] = -2
    else:
        out[i] = voxel_address(grid, neighbor * 8)


@wp.func
def _neighbor(field: ValueField, cache: wp.array[int], i: int, dx: int, dy: int, dz: int):
    x = ((i >> 6) & 7) + dx
    y = ((i >> 3) & 7) + dy
    z = (i & 7) + dz
    leaf = i >> 9
    base = leaf << 9
    if x < 0 or x >= 8 or y < 0 or y >= 8 or z < 0 or z >= 8:
        j = (((x >> 3) + 1) * 3 + (y >> 3) + 1) * 3 + (z >> 3) + 1
        base = cache[leaf * 27 + j]
        if base == -2:
            return field.background
        if base == -1:
            return background_value(field, field.grid.leaf_coords[leaf] * 8 + wp.vec3i(x, y, z))
    return field.values[base + ((x & 7) << 6) + ((y & 7) << 3) + (z & 7)]


def _adjacency(field):
    device = field.values.device
    out = wp.empty(len(field.grid.leaf_coords) * 27, int, device=device)
    if len(out):
        wp.launch(_neighbors, len(out), [field.grid], [out], device=device, record_tape=False)
    return out


@wp.kernel
def _taper(values: wp.array[float], width: float, out: wp.array[float]):
    i = wp.tid()
    out[i] = wp.clamp(width - wp.abs(values[i]), 0.0, 1.0)


@wp.kernel
def _curvature(
    field: ValueField, cache: wp.array[int], band: wp.array[float], speed: wp.array[wp.vec3], weights: wp.array[wp.vec2]
):
    i = wp.tid()
    u = field.values[i]
    scale = float(1.0)
    if band.shape[0] > 0:
        scale = band[i]
    if scale == 0.0:
        speed[i] = wp.vec3(u, 0.0, 0.0)
        weights[i] = wp.vec2(0.0)
        return
    xp = _neighbor(field, cache, i, 1, 0, 0)
    xm = _neighbor(field, cache, i, -1, 0, 0)
    yp = _neighbor(field, cache, i, 0, 1, 0)
    ym = _neighbor(field, cache, i, 0, -1, 0)
    zp = _neighbor(field, cache, i, 0, 0, 1)
    zm = _neighbor(field, cache, i, 0, 0, -1)
    x, y, z = 0.5 * (xp - xm), 0.5 * (yp - ym), 0.5 * (zp - zm)
    xx, yy, zz = xp + xm - 2.0 * u, yp + ym - 2.0 * u, zp + zm - 2.0 * u
    xy = 0.25 * (
        _neighbor(field, cache, i, 1, 1, 0)
        + _neighbor(field, cache, i, -1, -1, 0)
        - _neighbor(field, cache, i, 1, -1, 0)
        - _neighbor(field, cache, i, -1, 1, 0)
    )
    xz = 0.25 * (
        _neighbor(field, cache, i, 1, 0, 1)
        + _neighbor(field, cache, i, -1, 0, -1)
        - _neighbor(field, cache, i, 1, 0, -1)
        - _neighbor(field, cache, i, -1, 0, 1)
    )
    yz = 0.25 * (
        _neighbor(field, cache, i, 0, 1, 1)
        + _neighbor(field, cache, i, 0, -1, -1)
        - _neighbor(field, cache, i, 0, 1, -1)
        - _neighbor(field, cache, i, 0, -1, 1)
    )
    g2 = wp.max(x * x + y * y + z * z, 1.0e-8)
    norm = wp.sqrt(g2)
    projected = (x * x * xx + y * y * yy + z * z * zz + 2.0 * (x * y * xy + x * z * xz + y * z * yz)) / g2
    curvature = (xx + yy + zz - projected) / norm
    surface_weight = float(0.0)
    if wp.abs(u) < 1.5:
        surface_weight = scale * norm * (1.0 + wp.cos(wp.pi * u / 1.5)) / 3.0
    weights[i] = wp.vec2(curvature * surface_weight, surface_weight)
    speed[i] = wp.vec3(u, curvature, norm * scale)


@wp.kernel
def _reduce_weights(values: wp.array[wp.vec2], out: wp.array[wp.vec2]):
    j = wp.tid() * 32
    total = wp.vec2(0.0)
    for k in range(32):
        if j + k < values.shape[0]:
            total += values[j + k]
    out[wp.tid()] = total


@wp.kernel
def _euler(speed: wp.array[wp.vec3], total: wp.array[wp.vec2], constrained: int, dt: float, out: wp.array[float]):
    i = wp.tid()
    u = speed[i]
    mean = float(0.0)
    if constrained:
        sums = total[0]
        if sums[1] > 0.0:
            mean = sums[0] / sums[1]
    out[i] = u[0] + dt * u[2] * (u[1] - mean)


def mean_curvature_flow(
    field: ValueField, dt: float, *, steps: int = 1, preserve_volume: bool = True, half_width: float | None = None
) -> ValueField:
    """Evolve a negative-inside level set with a 19-point central-difference stencil.

    Uses explicit Euler integration on the allocated input blocks. Masked slots
    start at their signed background values. `dt` is
    in squared voxels. Choose a stable step (e.g. 0.1 on the unit lattice). For a
    closed surface, `preserve_volume` subtracts the interface-weighted mean
    curvature using a cosine delta of support 1.5 voxels. This preserves volume to
    the accuracy of the spatial and temporal discretization. Optional `half_width`
    tapers updates over the outermost voxel of the initial distance band. All
    intermediates are distinct when recorded by Warp Tape. Missing data is read
    through the field's background and signed interior tiles.
    """
    dt = float(dt)
    steps = operator.index(steps)
    if not math.isfinite(dt) or dt < 0 or steps < 0:
        raise ValueError("dt and steps must be finite and nonnegative")
    if half_width is not None and (not math.isfinite(half_width) or half_width <= 0):
        raise ValueError("half_width must be finite and positive")
    device, n = field.values.device, len(field.values)
    if not n or not steps or not dt:
        return field
    field = materialize_blocks(field)
    cache = _adjacency(field)
    grad = field.values.requires_grad
    band = wp.empty(n if half_width is not None else 0, float, device=device, requires_grad=grad)
    if len(band):
        wp.launch(_taper, n, [field.values, half_width], [band], device=device)
    current = field
    for _ in range(steps):
        speeds = wp.empty(n, wp.vec3, device=device, requires_grad=grad)
        weights = wp.empty(n, wp.vec2, device=device, requires_grad=grad)
        wp.launch(_curvature, n, [current, cache, band], [speeds, weights], device=device)
        if preserve_volume:
            while len(weights) > 1:
                subtotal = wp.empty((len(weights) + 31) // 32, wp.vec2, device=device, requires_grad=grad)
                wp.launch(_reduce_weights, len(subtotal), [weights], [subtotal], device=device)
                weights = subtotal
        values = wp.empty(n, float, device=device, requires_grad=grad)
        wp.launch(_euler, n, [speeds, weights, int(preserve_volume), dt], [values], device=device)
        current = _field_like(field, field.grid, values)
    return current


@wp.func
def _slope(a: wp.float64, b: wp.float64):
    if a * b > wp.float64(0.0):
        return wp.float64(2.0) * a * b / (a + b)
    return wp.float64(0.0)


@wp.func
def _hermite(a: float, b: float, c: float, d: float, offset: wp.float64):
    # The harmonic mean multiplies two differences. Finite float32 samples
    # can underflow or overflow that product even on a straight line.
    prev, base, end, after = wp.float64(a), wp.float64(b), wp.float64(c), wp.float64(d)
    u = offset
    if offset < wp.float64(0):
        prev, base, end, after = after, end, base, prev
        u = -offset
    delta = end - base
    s0 = _slope(base - prev, delta)
    s1 = _slope(delta, after - end)
    quadratic = wp.float64(3.0) * delta - wp.float64(2.0) * s0 - s1
    cubic = s0 + s1 - wp.float64(2.0) * delta
    return float(base + u * (s0 + u * (quadratic + u * cubic)))


# Each query reads 4x4x4 samples. Keep lines and planes callable so CUDA does
# not duplicate all 64 sparse lookup adjoints into a single enormous function.
@wp.func(inline=False)
def _cubic_x(field: ValueField, p: wp.vec3l, t: wp.float64):
    x = wp.vec3l(1, 0, 0)
    return _hermite(
        _read_extended(field, p - x),
        _read_extended(field, p),
        _read_extended(field, p + x),
        _read_extended(field, p + wp.int64(2) * x),
        t,
    )


@wp.func(inline=False)
def _cubic_xy(field: ValueField, p: wp.vec3l, t: wp.vec3d):
    y = wp.vec3l(0, 1, 0)
    return _hermite(
        _cubic_x(field, p - y, t[0]),
        _cubic_x(field, p, t[0]),
        _cubic_x(field, p + y, t[0]),
        _cubic_x(field, p + wp.int64(2) * y, t[0]),
        t[1],
    )


@wp.func
def _sample_cubic_wide(field: ValueField, p: wp.vec3d):
    if _outside_cubic_support(p):
        return field.background
    q = _cell_floor(p)
    # A query just below zero is close to the right endpoint even when its
    # distance from -1 rounds to exactly one. Anchor the cubic at the nearer end.
    t = wp.vec3d()
    for axis in range(wp.static(3)):
        anchor = q[axis]
        if p[axis] - wp.float64(anchor) > wp.float64(0.5):
            anchor += wp.int64(1)
        t[axis] = p[axis] - wp.float64(anchor)
    z = wp.vec3l(0, 0, 1)
    return _hermite(
        _cubic_xy(field, q - z, t),
        _cubic_xy(field, q, t),
        _cubic_xy(field, q + z, t),
        _cubic_xy(field, q + wp.int64(2) * z, t),
        t[2],
    )


@wp.func
def sample_monotone_cubic(field: ValueField, p: wp.vec3):
    """Tricubic Hermite interpolation with monotone 1-D slopes, in voxel coordinates."""
    return _sample_cubic_wide(field, wp.vec3d(p))


def _advection_kernel(sample):
    @wp.kernel(module="unique")
    def advect_values(field: ValueField, grid: Grid, velocity: wp.array[wp.vec3], dt: float, out: wp.array[float]):
        i = wp.tid()
        p = slot_coord(grid.leaf_coords[i >> 9], i)
        j = wp.where(velocity.shape[0] == 1, 0, i)
        out[i] = sample(field, wp.vec3d(p) - wp.float64(dt) * wp.vec3d(velocity[j]))

    return advect_values


_advect_linear = _advection_kernel(_sample_linear_wide)
_advect_cubic = _advection_kernel(_sample_cubic_wide)


def advect(field: ValueField, velocity: wp.array, dt: float, *, grid=None, interpolation: str = "linear") -> wp.array:
    """Semi-Lagrangian backtrace in voxel units, sampled on `grid` or the source blocks.

    The default destination covers every voxel in each allocated input leaf.
    Velocity is a Warp vec3 array with one entry per destination voxel, or a
    single entry for constant velocity. Return a dense float32 leaf array in
    destination order. Boundary samples use the input field's signed background.
    Both source values and velocity can participate in a Warp Tape.
    """
    target = _as_blocks(field.grid) if grid is None else grid
    device = field.values.device
    _check_target(target, device)
    if (
        velocity.dtype != wp.vec3
        or velocity.ndim != 1
        or velocity.device != device
        or len(velocity) not in (1, target.active_count)
    ):
        raise ValueError("velocity must be a vec3 array on the field device, length 1 or the destination voxel count")
    if interpolation not in ("linear", "monotone_cubic") or not math.isfinite(dt):
        raise ValueError("expected linear/monotone_cubic interpolation and a finite step")
    result = wp.empty(
        target.active_count, float, device=device, requires_grad=field.values.requires_grad or velocity.requires_grad
    )
    if len(result):
        kernel = _advect_linear if interpolation == "linear" else _advect_cubic
        wp.launch(kernel, len(result), [field, target, velocity, dt], [result], device=device)
    return result


@wp.func
def _crosses(a: float, b: float):
    return (a < 0.0 and b >= 0.0) or (a > 0.0 and b <= 0.0)


@wp.func
def _axis_distance(a: float, left: float, right: float):
    # For two crossings on an axis keep the closer interpolated zero.
    denom = wp.float64(0.0)
    if _crosses(a, left):
        denom = wp.abs(wp.float64(a) - wp.float64(left))
    if _crosses(a, right):
        denom = wp.max(denom, wp.abs(wp.float64(a) - wp.float64(right)))
    return denom


@wp.kernel
def _seeds(source: ValueField, cache: wp.array[int], width: float, out: wp.array[float]):
    i = wp.tid()
    a = source.values[i]
    if a == 0.0:
        out[i] = 0.0
    else:
        x = _axis_distance(a, _neighbor(source, cache, i, -1, 0, 0), _neighbor(source, cache, i, 1, 0, 0))
        y = _axis_distance(a, _neighbor(source, cache, i, 0, -1, 0), _neighbor(source, cache, i, 0, 1, 0))
        z = _axis_distance(a, _neighbor(source, cache, i, 0, 0, -1), _neighbor(source, cache, i, 0, 0, 1))
        norm = wp.length(wp.vec3d(x, y, z))
        if norm > wp.float64(0.0):
            out[i] = wp.min(width, float(wp.abs(wp.float64(a)) / norm))
        else:
            out[i] = width


@wp.kernel
def _eikonal(magnitude: ValueField, cache: wp.array[int], out: wp.array[float]):
    i = wp.tid()
    a = wp.min(wp.abs(_neighbor(magnitude, cache, i, -1, 0, 0)), wp.abs(_neighbor(magnitude, cache, i, 1, 0, 0)))
    b = wp.min(wp.abs(_neighbor(magnitude, cache, i, 0, -1, 0)), wp.abs(_neighbor(magnitude, cache, i, 0, 1, 0)))
    c = wp.min(wp.abs(_neighbor(magnitude, cache, i, 0, 0, -1)), wp.abs(_neighbor(magnitude, cache, i, 0, 0, 1)))
    # Keep a permutation of the axes. Separate min/max adjoints both select
    # the same input on ties, even when the quadratic depends on both axes.
    if a > b:
        a, b = b, a
    if b > c:
        b, c = c, b
    if a > b:
        a, b = b, a
    d = a + 1.0
    if d > b:
        d = 0.5 * (a + b + wp.sqrt(wp.max(0.0, 2.0 - (a - b) * (a - b))))
    if d > c:
        d = (a + b + c + wp.sqrt(wp.max(0.0, 3.0 - (a - b) * (a - b) - (a - c) * (a - c) - (b - c) * (b - c)))) / 3.0
    out[i] = wp.min(magnitude.values[i], d)


@wp.kernel
def _restore_sign(source: wp.array[float], magnitude: wp.array[float], out: wp.array[float]):
    i = wp.tid()
    out[i] = wp.where(source[i] < 0.0, -magnitude[i], magnitude[i])


def _distance_params(field, half_width, iterations):
    width = float(half_width)
    if not math.isfinite(width) or width <= 0:
        raise ValueError("half_width must be positive and finite")
    if not math.isfinite(field.background) or field.background == 0.0:
        raise ValueError("distance reconstruction requires a finite, nonzero exterior background")
    n = math.ceil(width * math.sqrt(3)) + 1 if iterations is None else operator.index(iterations)
    if n < 0:
        raise ValueError("iterations must be nonnegative")
    return width, n


def reinitialize_sdf(field: ValueField, half_width: float, *, iterations: int | None = None) -> ValueField:
    """Reconstruct a truncated signed distance on the allocated input blocks.

    Each masked slot starts at its signed background value.

    Axial sign changes seed subvoxel distances using interpolated intercepts.
    Synchronous first-order upwind Eikonal updates extend unsigned distances
    before restoring the input sign. Distances and half-width are in voxel units.
    Missing tiles retain their sign and take magnitude half_width. The default is
    ceil(sqrt(3) * half_width) + 1 updates. Zero iterations returns only the seeds.
    """
    width, iterations = _distance_params(field, half_width, iterations)
    field = materialize_blocks(field)
    result = _field_like(field, field.grid, wp.empty_like(field.values))
    result.background = math.copysign(width, field.background)
    n = len(field.values)
    if n:
        cache = _adjacency(field)
        device = field.values.device
        current = wp.empty_like(field.values)
        wp.launch(_seeds, n, [field, cache, width], [current], device=device)
        for _ in range(iterations):
            step = wp.empty_like(current)
            wp.launch(_eikonal, n, [_field_like(result, field.grid, current), cache], [step], device=device)
            current = step
        wp.launch(_restore_sign, n, [field.values, current], [result.values], device=device)
    return result


@wp.kernel
def _band_marks(field: ValueField, cache: wp.array[int], crossed: wp.array[int], retain: wp.array[int]):
    i = wp.tid()
    leaf = i >> 9
    a = field.values[i]
    if (a < 0.0) != (background_value(field, field.grid.leaf_coords[leaf] * 8) < 0.0):
        wp.atomic_max(retain, leaf, 1)
    if (
        a == 0.0
        or _crosses(a, _neighbor(field, cache, i, -1, 0, 0))
        or _crosses(a, _neighbor(field, cache, i, 1, 0, 0))
        or _crosses(a, _neighbor(field, cache, i, 0, -1, 0))
        or _crosses(a, _neighbor(field, cache, i, 0, 1, 0))
        or _crosses(a, _neighbor(field, cache, i, 0, 0, -1))
        or _crosses(a, _neighbor(field, cache, i, 0, 0, 1))
    ):
        wp.atomic_max(crossed, leaf, 1)


@wp.kernel(enable_backward=False)
def _mark_tile_interfaces(field: ValueField, flags: wp.array[int]):
    i = wp.tid()
    # Each sign-changing face has exactly one side whose sign differs from the
    # exterior, including faces on the outer boundary of the stored sign box.
    if (field.tile_signs[i] < wp.int8(0)) == (field.background < 0.0):
        return
    tile = _box_coord(field.tile_origin, field.tile_shape, i)
    if voxel_address(field.grid, tile * 8) >= 0:
        return
    for axis in range(wp.static(3)):
        for step in range(2):
            other = wp.vec3i(tile)
            other[axis] += 2 * step - 1
            if other[axis] < -268435456 or other[axis] > 268435455:
                flags[i] = 1
                return
            p = other * 8
            if (background_value(field, p) < 0.0) == (field.background < 0.0) and voxel_address(field.grid, p) < 0:
                flags[i] = 1
                return


def rebuild_band(field: ValueField, half_width: float, *, iterations: int | None = None) -> ValueField:
    """Allocate blocks around sign-changing edges and reconstruct a distance band.

    Sign changes between adjacent inactive tiles seed a band as well as crossings
    touching resident samples. Signed tile boxes are scanned on the grid device.
    A one-stencil margin protects reconstructed distances near the output band.
    Distant blocks with the same sign as their inactive tile are dropped. Distant
    blocks with the opposite sign stay allocated, preserving enclosed material
    even when the input has only an exterior background. Topology selection is
    discrete; recorded values follow the chosen topology.
    """
    width, iterations = _distance_params(field, half_width, iterations)
    field = materialize_blocks(field)
    coords = field.grid.leaf_coords
    device = coords.device
    seeds = kept = wp.empty(0, wp.vec3i, device=device)
    if len(coords):
        crossed = wp.zeros(len(coords) + 1, int, device=device)
        retain = wp.zeros_like(crossed)
        wp.launch(
            _band_marks,
            len(field.values),
            [field, _adjacency(field)],
            [crossed, retain],
            device=device,
            record_tape=False,
        )
        seeds, kept = _select_coords(coords, crossed), _select_coords(coords, retain)
    if len(field.tile_signs):
        flags = wp.zeros(len(field.tile_signs) + 1, int, device=device)
        wp.launch(_mark_tile_interfaces, len(field.tile_signs), [field], [flags], device=device, record_tape=False)
        seeds = _combine_coords(seeds, _box_leaves(field.tile_origin, field.tile_shape, flags))
    if not len(coords) and not len(seeds):
        return reinitialize_sdf(field, width, iterations=iterations)
    near = _padded_coords(seeds, math.ceil((width + 1) / 8))
    grid = build_blocks(_combine_coords(near, kept), layout="tree" if field.grid.directory.tree else "hash")
    return reinitialize_sdf(_resample_blocks(field, grid), width, iterations=iterations)
