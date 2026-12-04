# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Ray intersection with the continuous trilinear interpolant of a value field."""

import math
from typing import Any

import warp as wp

from ._arithmetic import product_error, sum_error
from .field import ValueField, _cell_gradient, _CornersD, _trilinear, _value_corners, background_value
from .grid import probe_extent, voxel_address
from .rays import (
    _DOUBLE_MAX,
    _UNIT_TIME_LIMIT,
    _clip,
    _crossings,
    _entry_cell,
    _forward_cell,
    _may_round_planes,
    _ray_box,
    _scaled_direction,
    _unresolved_suffix,
)

_ROUNDOFF = wp.constant(wp.float64(16.0 * 2.220446049250313e-16))
_NAN = wp.constant(wp.float64(float("nan")))


@wp.func
def _blend_residuals(a: wp.vec2d, b: wp.vec2d, t: wp.float64):
    # Track the high and low parts of a + t*(b-a) at a cancellation.
    if t == wp.float64(0):
        return a
    if t == wp.float64(1):
        return b
    x, y, u = a, b, t
    if t > wp.float64(0.5):
        x, y, u = b, a, wp.float64(1) - t
    delta = y[0] - x[0]
    step = u * delta
    value = x[0] + step
    error = sum_error(x[0], step, value) + product_error(u, delta, step)
    error += u * sum_error(y[0], -x[0], delta) + wp.lerp(x[1], y[1], u)
    total = value + error
    return wp.vec2d(total, sum_error(value, error, total))


@wp.func
def _bilinear_residuals(v: wp.vec4d, low: wp.vec4d, u: wp.float64, w: wp.float64):
    a = _blend_residuals(wp.vec2d(v[0], low[0]), wp.vec2d(v[1], low[1]), w)
    b = _blend_residuals(wp.vec2d(v[2], low[2]), wp.vec2d(v[3], low[3]), w)
    return _blend_residuals(a, b, u)[0]


@wp.func
def _level_residual(v: _CornersD, low: _CornersD, compensated: bool, limit: wp.float64, q: wp.vec3d):
    value = _trilinear(v, q)
    if compensated:
        value += _trilinear(low, q)
    if limit > wp.float64(0) and wp.abs(value) <= limit:
        # Opposing faces can hide a genuine crossing even at zero isovalue.
        # Re-evaluate with low parts through the three interpolation stages.
        z = wp.vec4d()
        err = wp.vec4d()
        for k in range(wp.static(4)):
            a = wp.vec2d(v[2 * k], low[2 * k])
            b = wp.vec2d(v[2 * k + 1], low[2 * k + 1])
            pair = _blend_residuals(a, b, q[2])
            z[k] = pair[0]
            err[k] = pair[1]
        return _bilinear_residuals(z, err, q[0], q[1])
    return value


@wp.func
def _root_gradient(v: _CornersD, q: wp.vec3d):
    g = _cell_gradient(v, q)
    limit = _ROUNDOFF * wp.max(wp.abs(v))
    # Small samples on opposite large faces can disappear in their edge
    # differences. Recover their slope only in cells with that dynamic range.
    mixed = bool(False)
    for k in range(wp.static(8)):
        mixed = mixed or (v[k] != wp.float64(0) and wp.abs(v[k]) <= limit)
    if mixed:
        for axis in range(wp.static(3)):
            if wp.abs(g[axis]) <= limit:
                u = wp.static((axis + 1) % 3)
                w = wp.static((axis + 2) % 3)
                edges = wp.vec4d()
                low = wp.vec4d()
                for j in range(wp.static(4)):
                    # The four parallel edges are indexed by their two other axes.
                    i = wp.static((j // 2) * (4 >> u) + (j % 2) * (4 >> w))
                    a, b = v[i], v[i + (4 >> axis)]
                    edges[j] = b - a
                    low[j] = sum_error(b, -a, edges[j])
                g[axis] = _bilinear_residuals(edges, low, q[u], q[w])
    return g


@wp.func
def _residual_scale(slope: wp.float64, ray_scale: wp.float64):
    # Normalize steep fields before interpolating when the ray is also fast.
    # Otherwise the cotangent of the scalar residual can underflow while its
    # product with a spatial derivative is still representable.
    if ray_scale >= wp.float64(1):
        return wp.max(wp.float64(1), wp.abs(slope))
    return wp.float64(1)


@wp.func
def _first_root(raw: _CornersD, v: _CornersD, level: wp.float64, q0: wp.vec3d, q1: wp.vec3d):
    # Restrict the field to the segment in the cell. Endpoint values and slopes
    # fully determine the cubic. Split at derivative zeros before testing signs:
    # a single cell can contain three crossings or a double root.
    # Subtracting a large isovalue can round distinct corners onto the same
    # number and turn a positive residual into a false plateau. Retain the
    # lost bits only in cells where the threshold subtraction rounded.
    low = _CornersD()
    compensated = bool(False)
    if level != wp.float64(0):
        for k in range(wp.static(8)):
            low[k] = sum_error(raw[k], -level, v[k])
            compensated = compensated or low[k] != wp.float64(0)
    limit = _ROUNDOFF * wp.max(wp.abs(v))
    f0 = _level_residual(v, low, compensated, limit, q0)
    f1 = _level_residual(v, low, compensated, limit, q1)
    g0, g1 = _root_gradient(raw, q0), _root_gradient(raw, q1)
    zero, one = wp.float64(0), wp.float64(1)
    if f0 == zero:
        return zero, False
    c, m1 = wp.dot(g0, q1 - q0), wp.dot(g1, q1 - q0)
    a = c + m1 - wp.float64(2) * (f1 - f0)
    b = wp.float64(3) * (f1 - f0) - wp.float64(2) * c - m1
    if a == zero and b == zero:
        if (f0 < zero and f1 >= zero) or (f0 > zero and f1 <= zero):
            return f0 / (f0 - f1), False
        return wp.float64(-1), False
    # The derivative is 3*a*x^2 + 2*b*x + c. Use the cancellation-safe
    # quadratic formula; clamping irrelevant critical points preserves order.
    cuts = wp.vec3d(one)
    if a == zero:
        if b != zero:
            cuts[0] = wp.clamp(-c / (wp.float64(2) * b), zero, one)
    else:
        disc = b * b - wp.float64(3) * a * c
        if disc >= zero:
            h = -b - wp.where(b >= zero, wp.sqrt(disc), -wp.sqrt(disc))
            if h != zero:
                r, s = h / (wp.float64(3) * a), c / h
                cuts[0] = wp.clamp(wp.min(r, s), zero, one)
                cuts[1] = wp.clamp(wp.max(r, s), zero, one)

    start, left = zero, f0
    for k in range(3):
        end = cuts[k]
        if end > start:
            right = wp.float64(f1)
            if end < one:
                # Tensor-product evaluation avoids cancellation near the far endpoint
                # of a power-basis cubic. Its local error scales with the weighted
                # magnitudes of the corners that actually contribute at this point.
                point = wp.lerp(q0, q1, end)
                right = _level_residual(v, low, compensated, limit, point)
                # A ray can lie on a plane where two large opposing faces
                # cancel throughout. Its restricted cubic then has a much
                # smaller scale than the magnitudes of those same corners.
                ray_scale = wp.max(wp.max(wp.abs(f0), wp.abs(f1)), wp.max(wp.abs(c), wp.abs(m1)))
                scale = wp.min(_trilinear(wp.abs(v), point), ray_scale)
                if wp.abs(right) <= _ROUNDOFF * scale:
                    return end, True
            if (left < zero and right > zero) or (left > zero and right < zero):
                lo, hi = wp.float64(start), wp.float64(end)
                # Continue to adjacent binary64 parameters. A fixed 53 halvings
                # only resolves the neighborhood of one, and can lose the slope
                # of a small but representable first root near the ray origin.
                for _ in range(1076):
                    mid = wp.float64(0.5) * (lo + hi)
                    if mid == lo or mid == hi:
                        return mid, False
                    value = _level_residual(v, low, compensated, limit, wp.lerp(q0, q1, mid))
                    if value == zero:
                        return mid, False
                    if (value < zero) == (left < zero):
                        lo = mid
                    else:
                        hi = mid
                return wp.float64(0.5) * (lo + hi), False
            if right == zero:
                return end, False
            start, left = end, right
    return wp.float64(-1), False


@wp.struct
class _Hit:
    cell: wp.vec3i
    position: wp.vec3d
    gradient: wp.vec3d
    reference: wp.float64
    slope: wp.float64
    scale: wp.float64


@wp.func
def _isovalue(level: wp.float64):
    return level


@wp.func
def _isovalue(level: wp.array[Any]):
    return wp.float64(level[0])


@wp.kernel(enable_backward=False)
def _intersect(
    field: ValueField,
    origins: wp.array[Any],
    directions: wp.array[Any],
    box_low: wp.vec3i,
    box_high: wp.vec3l,
    resident_low: wp.vec3i,
    resident_high: wp.vec3l,
    threshold: Any,
    times: wp.array[wp.float64],
    hits: wp.array[_Hit],
):
    i = wp.tid()
    level = _isovalue(threshold)
    if not wp.isfinite(level):
        times[i] = _NAN
        return
    low, high = box_low, box_high
    if level != wp.float64(field.background):
        low, high = resident_low, resident_high
        if wp.min(high - wp.vec3l(low)) <= wp.int64(0):
            times[i] = wp.float64(-1)
            return
    o, direction = wp.vec3d(origins[i]), wp.vec3d(directions[i])
    scale = wp.max(wp.abs(direction))
    zero, one = wp.float64(0), wp.float64(1)
    times[i] = wp.float64(-1)
    if scale == zero or not wp.isfinite(o) or not wp.isfinite(direction):
        return
    d = _scaled_direction(direction, scale)
    span = _clip(o, d, low, high)
    if span[1] < span[0]:
        return
    if span[0] >= _UNIT_TIME_LIMIT:
        times[i] = _NAN
        return
    if _unresolved_suffix(span[1], o, d, low, high):
        # Search the representable prefix first. A miss there leaves the
        # remaining domain unresolved; an earlier first crossing is still valid.
        times[i] = _NAN
        span[1] = _UNIT_TIME_LIMIT
    t = span[0]
    p = _entry_cell(o, d, t, low, high)
    may_round = _may_round_planes(o, d, low, high)
    while t < span[1]:
        loc = probe_extent(field.grid, p)
        width = loc[1]
        if width > 8 and field.tile_signs.shape[0]:
            # Only a missing node overlapping the signed tile box can vary by
            # leaf. Everywhere else retain the larger uniform tree extent.
            leaf_width = width >> 3
            overlaps = bool(True)
            for axis in range(3):
                node = (p[axis] >> 3) & -leaf_width
                lo = field.tile_origin[axis]
                if node + leaf_width <= lo or node >= lo + field.tile_shape[axis]:
                    overlaps = False
            if overlaps:
                width = 8
        base = wp.vec3l()
        for axis in range(3):
            base[axis] = wp.int64(p[axis]) & -wp.int64(width)
        # Traversing missing regions is safe only where all eight samples share
        # that background. The last layer of cells interpolates across its seam.
        skip = loc[0] < 0 and wp.max(wp.vec3l(p) - base) < wp.int64(width - 1)
        lower, upper = wp.vec3l(p), wp.vec3l(p) + wp.vec3l(1)
        if skip:
            lower, upper = base, base + wp.vec3l(wp.int64(width - 1))

        boundary = wp.vec3l()
        cross = wp.vec3d(_DOUBLE_MAX)
        for axis in range(3):
            if d[axis] != zero:
                boundary[axis] = wp.where(d[axis] > zero, upper[axis], lower[axis])
                cross[axis] = (wp.float64(boundary[axis]) - o[axis]) / d[axis]
        if may_round:
            cross = _crossings(cross, boundary, o, d, t, span[1])
        leave = wp.min(span[1], wp.min(cross))
        if leave <= t:
            times[i] = _NAN
            return
        fraction = wp.float64(-1)
        stationary = bool(False)
        raw = _CornersD()
        v = _CornersD()
        if skip:
            if wp.float64(background_value(field, p)) == level:
                fraction = zero
        else:
            raw = _CornersD(_value_corners(field, p, loc[0]))
            v = raw - _CornersD(level)
            if wp.isfinite(v) and wp.min(v) <= zero and wp.max(v) >= zero:
                q0 = wp.vec3d()
                q1 = wp.vec3d()
                for axis in range(3):
                    q0[axis] = wp.clamp((o[axis] - wp.float64(p[axis])) + t * d[axis], zero, one)
                    q1[axis] = wp.clamp((o[axis] - wp.float64(p[axis])) + leave * d[axis], zero, one)
                fraction, stationary = _first_root(raw, v, level, q0, q1)
        if fraction >= zero:
            time = wp.lerp(t, leave, fraction) / scale
            if not wp.isfinite(time) or (
                zero < fraction and fraction < one and not (t / scale < time and time < leave / scale)
            ):
                times[i] = _NAN
                return
            times[i] = time
            if hits.shape[0]:
                hit = _Hit()
                hit.cell = p
                hit.scale = scale
                if not skip and not stationary and wp.isfinite(time):
                    q = (o - wp.vec3d(p)) + time * direction
                    hit.position = q
                    grad = _root_gradient(raw, q)
                    slope = wp.dot(grad, d)
                    hit.slope = wp.where(wp.abs(slope) > _ROUNDOFF * wp.dot(wp.abs(grad), wp.abs(d)), slope, zero)
                    unit = _residual_scale(hit.slope, scale)
                    hit.gradient = grad / unit
                    hit.reference = _trilinear(v / unit, q)
                hits[i] = hit
            return
        if leave >= span[1]:
            return
        next_p = _forward_cell(o + leave * d, d, low, high)
        for axis in range(3):
            if cross[axis] == leave:
                next_p[axis] = int(boundary[axis] - wp.int64(int(d[axis] < zero)))
            else:
                next_p[axis] = int(wp.clamp(wp.int64(next_p[axis]), lower[axis], upper[axis] - wp.int64(1)))
        p, t = next_p, leave


@wp.kernel
def _differentiate_hit(
    field: ValueField,
    origins: wp.array[Any],
    directions: wp.array[Any],
    threshold: Any,
    times: wp.array[wp.float64],
    hits: wp.array[_Hit],
    out: wp.array[wp.float64],
):
    i = wp.tid()
    t = times[i]
    if t >= wp.float64(0) and hits[i].slope != wp.float64(0):
        # Freeze cell and root selection. Differentiating F(o+t*d)=level gives
        # dt = (dlevel - dF)/(grad F . d). The reference preserves the forward t.
        hit = hits[i]
        direction = wp.vec3d(directions[i])
        q = (wp.vec3d(origins[i]) - wp.vec3d(hit.cell)) + t * direction
        raw = _CornersD(_value_corners(field, hit.cell, voxel_address(field.grid, hit.cell)))
        v = raw - _CornersD(_isovalue(threshold))
        unit = _residual_scale(hit.slope, hit.scale)
        # Separate the field variation at fixed position from the local motion.
        # Edge differences preserve shallow slopes shared by two large faces.
        value = _trilinear(v / unit, hit.position)
        value += wp.dot(q - hit.position, hit.gradient)
        slope = (hit.slope / unit) * hit.scale
        if wp.isfinite(slope) and slope != wp.float64(0):
            # A tiny ray direction can have a representable total slope even
            # when the reciprocal of the direction scale alone overflows.
            out[i] = t + (hit.reference - value) / slope
        else:
            out[i] = t + ((hit.reference - value) / (hit.slope / unit)) / hit.scale
    else:
        out[i] = t


def intersect_isosurface(
    field: ValueField, origins: wp.array, directions: wp.array, lower, upper, level: float | wp.array = 0.0
) -> wp.array:
    """Find each forward ray's first intersection with a trilinearly interpolated scalar level.

    Rays and bounds use voxel-center index coordinates. The result is a float64 array of
    parameters in origin + t * direction. Each integer cell from lower (inclusive) through
    upper (exclusive) interpolates its eight field samples, including signed backgrounds.
    A corner beyond the signed voxel lattice takes the exterior background.
    A ray must traverse a positive-length part of this box; both segment endpoints count.
    Cells with a nonfinite corner are skipped. Zero or nonfinite rays and misses return -1.
    An earlier representable crossing is returned even if a later cell lies beyond binary64
    resolution. Axis crossings at the same rounded traversal time are simultaneous. An unresolved
    traversal or an interior root that rounds onto a cell endpoint returns NaN.

    The first root counts even when a cell has multiple crossings, a tangency, or an interval
    at the level. At an interior extremum values within float64 evaluation roundoff are treated
    as contact. Tape differentiates an isolated transverse crossing in its selected cell with
    respect to field values, origins, directions and the level. At seams this is a one-sided derivative.
    Misses, plateaus and stationary contacts have zero adjoints. Visibility changes are discrete.

    A finite Python level or a one-element float32/float64 array on the field device sets the
    same isovalue for every ray. A device level stays resident and can be optimized under Tape.
    A nonfinite device level produces NaN parameters.
    """
    device = field.values.device
    low, high = _ray_box(origins, directions, lower, upper, device)
    device_level = isinstance(level, wp.array)
    if device_level:
        if level.shape != (1,) or level.dtype not in (wp.float32, wp.float64) or level.device != device:
            raise ValueError("expected a one-element float32 or float64 level array on the field device")
    elif not math.isfinite(level):
        raise ValueError("expected a finite level")
    else:
        level = wp.float64(level)
    n = len(origins)
    differentiable = (
        field.values.requires_grad
        or origins.requires_grad
        or directions.requires_grad
        or (device_level and level.requires_grad)
    )
    # Outside the allocated leaves, signed tiles and their interpolation border
    # the field equals its exterior background. The kernel chooses its bounds
    # using the live device level, so graph replay can change the isovalue.
    leaves = []
    directory = field.grid.directory
    if len(field.grid.leaf_coords):
        leaves.append((directory.leaf_min, [v + 1 for v in directory.leaf_max]))
    if len(field.tile_signs):
        leaves.append((field.tile_origin, [a + b for a, b in zip(field.tile_origin, field.tile_shape, strict=True)]))
    resident_low, resident_high = wp.vec3i(low), wp.vec3l(low)
    if leaves:
        for axis in range(3):
            resident_low[axis] = max(low[axis], 8 * min(a[axis] for a, _ in leaves) - 1)
            resident_high[axis] = min(high[axis], 8 * max(b[axis] for _, b in leaves))
    times = wp.empty(n, wp.float64, device=device)
    hits = wp.empty(n if differentiable else 0, _Hit, device=device)
    if n:
        wp.launch(
            _intersect,
            n,
            [field, origins, directions, low, high, resident_low, resident_high, level],
            [times, hits],
            device=device,
            record_tape=False,
        )
    if differentiable:
        result = wp.empty_like(times, requires_grad=True)
        if n:
            wp.launch(_differentiate_hit, n, [field, origins, directions, level, times, hits], [result], device=device)
        return result
    return times
