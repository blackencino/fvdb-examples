# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Geometry predicates shared by the sparse triangle rasterizers."""

from typing import Any

import warp as wp


@wp.func
def limits(a: wp.vec3, b: wp.vec3, c: wp.vec3, width: int):
    low = wp.vec3i()
    high = wp.vec3i()
    for axis in range(3):
        low[axis] = int(wp.ceil(wp.min(a[axis], wp.min(b[axis], c[axis])))) - width
        high[axis] = int(wp.floor(wp.max(a[axis], wp.max(b[axis], c[axis])))) + width
    return low, high


@wp.func
def _distance_difference(q: wp.vec3d, a: wp.vec3d, b: wp.vec3d):
    # |a-q|² - |b-q|² with the common normal distance canceled.
    return wp.dot(a - b, (a - q) + (b - q))


@wp.func
def _closer(q: wp.vec3d, a: wp.vec3d, b: wp.vec3d):
    return _distance_difference(q, a, b) < wp.float64(0)


@wp.func
def _closest_frame(q: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    # A local anchor preserves the small weight of a very distant corner.
    # The cyclic permutation keeps the submitted winding.
    if _closer(q, b, a):
        if _closer(q, c, b):
            return c, a, b, 2
        return b, c, a, 1
    if _closer(q, c, a):
        return c, a, b, 2
    return a, b, c, 0


@wp.func
def _segment_parameter(q: wp.vec3d, edge: wp.vec3d):
    length_sq = wp.length_sq(edge)
    if length_sq == wp.float64(0):
        return wp.float64(0)
    return wp.clamp(wp.dot(q, edge) / length_sq, wp.float64(0), wp.float64(1))


@wp.func
def _cancels(value: wp.vec3d, terms: wp.vec3d):
    # Loss of more than 26 bits in a double sum can affect a float result.
    return wp.max(terms * wp.float64(1.4901161193847656e-8) - wp.abs(value)) > wp.float64(0)


@wp.func
def _conditioned(value: wp.vec3d, terms: wp.vec3d, alternate: wp.vec3d, other_terms: wp.vec3d):
    return wp.vec3d(
        wp.where(other_terms[0] < terms[0], alternate[0], value[0]),
        wp.where(other_terms[1] < terms[1], alternate[1], value[1]),
        wp.where(other_terms[2] < terms[2], alternate[2], value[2]),
    )


@wp.func
def _segment_point(q: wp.vec3d, a: wp.vec3d, b: wp.vec3d, t: wp.float64):
    x, y = (wp.float64(1) - t) * a, t * b
    point, terms = x + y, wp.abs(x) + wp.abs(y)
    if _cancels(point, terms):
        # The barycentric weights of a point near the origin on a long edge
        # can round to (0.5, 0.5). Project from the closest point to the origin.
        edge = b - a
        norm = wp.length_sq(edge)
        base = wp.cross(edge, wp.cross(a, b)) / norm
        along = edge * (wp.dot(edge, q) / norm)
        point = _conditioned(point, terms, base + along, wp.abs(base) + wp.abs(along))
    return point


@wp.func
def _segment_witness(q: wp.vec3d, a: wp.vec3d, b: wp.vec3d):
    if _closer(q, b, a):
        s = _segment_parameter(q - b, a - b)
        return _segment_point(q, b, a, s), s, wp.float64(1) - s
    t = _segment_parameter(q - a, b - a)
    return _segment_point(q, a, b, t), wp.float64(1) - t, t


@wp.func
def _area(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    # The original float32 products fit in double. Taking cross products
    # before translation retains a small corner between two remote vertices.
    x, y, z = wp.cross(a, b), wp.cross(b, c), wp.cross(c, a)
    s = x + y
    part = s - x
    error = (x - (s - part)) + (y - part)
    total = s + z
    last = total - s
    return total + (error + ((s - (total - last)) + (z - last)))


@wp.func
def _plane_coordinates(q: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    normal = _area(a, b, c)
    scale = wp.max(wp.abs(normal))
    if scale == wp.float64(0):
        return normal, wp.vec3d(wp.float64(-1))
    unit = normal / scale
    wa = wp.dot(_area(q, b, c) / scale, unit)
    wb = wp.dot(_area(a, q, c) / scale, unit)
    wc = wp.dot(_area(a, b, q) / scale, unit)
    return unit, wp.vec3d(wa, wb, wc) / wp.length_sq(unit)


@wp.func
def _thin_weights(q: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    _n, weights = _plane_coordinates(q, a, b, c)
    if wp.min(weights) >= wp.float64(0):
        return wp.vec2d(weights[1], weights[2])
    point, _a, b0 = _segment_witness(q, a, b)
    result = wp.vec2d(b0, wp.float64(0))
    candidate, _a1, c1 = _segment_witness(q, a, c)
    if _closer(q, candidate, point):
        point = candidate
        result = wp.vec2d(wp.float64(0), c1)
    edge, b2, c2 = _segment_witness(q, b, c)
    if _closer(q, edge, point):
        result = wp.vec2d(b2, c2)
    return result


@wp.func
def _thin(ab: wp.vec3d, ac: wp.vec3d, normal_sq: wp.float64):
    # Use the wider area predicate for nearly parallel or disparate edges.
    u, v = wp.length_sq(ab), wp.length_sq(ac)
    return normal_sq <= wp.float64(1e-12) * u * v or wp.min(u, v) <= wp.float64(1e-12) * wp.max(u, v)


@wp.func
def _edge_dist2(q: wp.vec3, a: wp.vec3, b: wp.vec3):
    # This path only handles ordinary-size raster triangles; preserve its
    # established rounding at the active band boundary.
    p, edge = q - a, b - a
    u = wp.clamp(wp.dot(p, edge) / wp.max(wp.dot(edge, edge), 1.0e-30), 0.0, 1.0)
    return wp.length_sq(p - u * edge)


@wp.func
def _edge_dist2(q: wp.vec3d, a: wp.vec3d, b: wp.vec3d):
    if _closer(q, b, a):
        a, b = b, a
    p, edge = q - a, b - a
    t = _segment_parameter(p, edge)
    along = t * edge
    residual, terms = p - along, wp.abs(p) + wp.abs(along)
    if _cancels(residual, terms):
        point = _segment_point(q, a, b, t)
        residual = _conditioned(residual, terms, q - point, wp.abs(q) + wp.abs(point))
    return wp.length_sq(residual)


@wp.func
def _frame_distance_sq(q: Any, a: Any, b: Any, c: Any):
    ab = b - a
    bc = c - b
    ca = a - c
    normal = wp.cross(ab, -ca)
    denom = wp.length_sq(normal)
    zero = type(denom)(0.0)
    p = q - a
    if (
        denom > zero
        and wp.dot(wp.cross(ab, p), normal) >= zero
        and wp.dot(wp.cross(bc, q - b), normal) >= zero
        and wp.dot(wp.cross(ca, q - c), normal) >= zero
    ):
        dot = wp.dot(normal, p)
        return dot * dot / denom
    return wp.min(_edge_dist2(q, a, b), wp.min(_edge_dist2(q, b, c), _edge_dist2(q, c, a)))


@wp.func
def _distance_sq(q: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    return _frame_distance_sq(q, a, b, c)


@wp.func
def _distance_sq(q: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    va, vb, vc, _ = _closest_frame(q, a, b, c)
    ab, ac = vb - va, vc - va
    if _thin(ab, ac, wp.length_sq(wp.cross(ab, ac))):
        n, bary = _plane_coordinates(q, va, vb, vc)
        if wp.min(bary) >= wp.float64(0):
            d = wp.dot(q - va, n)
            return d * d / wp.length_sq(n)
        return wp.min(_edge_dist2(q, va, vb), wp.min(_edge_dist2(q, vb, vc), _edge_dist2(q, vc, va)))
    return _frame_distance_sq(q, va, vb, vc)


@wp.func
def _frame_weights(q: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    ab, ac, ap = b - a, c - a, q - a
    scale = wp.max(wp.max(wp.abs(ab)), wp.max(wp.abs(ac)))
    if scale == wp.float64(0):
        return wp.vec2d(wp.float64(0))
    ab, ac, ap = ab / scale, ac / scale, ap / scale
    n = wp.cross(ab, ac)
    nn = wp.length_sq(n)
    if _thin(ab, ac, nn):
        return _thin_weights(q, a, b, c)
    if nn > wp.float64(0):
        wb = wp.dot(wp.cross(ap, ac), n)
        wc = wp.dot(wp.cross(ab, ap), n)
        if wb >= wp.float64(0) and wc >= wp.float64(0) and wb + wc <= nn:
            return wp.vec2d(wb / nn, wc / nn)
    # Compare all three segments, including collapsed edges. Subtract the
    # common |q-a|² term before comparing so a large normal distance does
    # not obscure differences between edges of a tiny triangle.
    t = _segment_parameter(ap, ab)
    v = ab * t
    best = wp.dot(v, v - wp.float64(2) * ap)
    weights = wp.vec2d(t, wp.float64(0))
    t = _segment_parameter(ap, ac)
    v = ac * t
    d = wp.dot(v, v - wp.float64(2) * ap)
    if d < best:
        weights = wp.vec2d(wp.float64(0), t)
        best = d
    t = _segment_parameter(ap - ab, ac - ab)
    v = ab + (ac - ab) * t
    if wp.dot(v, v - wp.float64(2) * ap) < best:
        weights = wp.vec2d(wp.float64(1) - t, t)
    return weights


@wp.func
def _closest_weights(q: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    """Store two weights in the deterministic local frame for the envelope derivative."""
    va, vb, vc, _ = _closest_frame(q, a, b, c)
    return _frame_weights(q, va, vb, vc)


@wp.func
def _project_frame(q: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, uv: wp.vec2d):
    w = wp.vec3d(wp.max(wp.float64(0), wp.float64(1) - (uv[0] + uv[1])), uv[0], uv[1])
    x, y, z = a * w[0], b * w[1], c * w[2]
    point, terms = x + y + z, wp.abs(x) + wp.abs(y) + wp.abs(z)
    if _cancels(point, terms):
        if w[0] == wp.float64(0):
            point = _segment_point(q, b, c, w[2])
        elif w[1] == wp.float64(0):
            point = _segment_point(q, a, c, w[2])
        elif w[2] == wp.float64(0):
            point = _segment_point(q, a, b, w[1])
        else:
            normal = _area(a, b, c)
            delta = normal * (wp.dot(q - a, normal) / wp.length_sq(normal))
            point = _conditioned(point, terms, q - delta, wp.abs(q) + wp.abs(delta))
    return point, w


@wp.func
def _residual(q: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, weights: wp.vec2d):
    va, vb, vc, _ = _closest_frame(q, a, b, c)
    p, ab, ac = q - va, (vb - va) * weights[0], (vc - va) * weights[1]
    residual, terms = p - ab - ac, wp.abs(p) + wp.abs(ab) + wp.abs(ac)
    if _cancels(residual, terms):
        point, _weights = _project_frame(q, va, vb, vc, weights)
        residual = _conditioned(residual, terms, q - point, wp.abs(q) + wp.abs(point))
    return residual


@wp.func
def closest_point_on_segment(q: wp.vec3, a: wp.vec3, b: wp.vec3):
    """Return the closest point and the weight of B on the closed segment AB."""
    p, va, vb = wp.vec3d(q), wp.vec3d(a), wp.vec3d(b)
    point, _a, t = _segment_witness(p, va, vb)
    return wp.vec3(point), float(t)


@wp.func
def _triangle_witness(p: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    va, vb, vc, anchor = _closest_frame(p, a, b, c)
    uv = _frame_weights(p, va, vb, vc)
    closest, weights = _project_frame(p, va, vb, vc, uv)
    if anchor == 1:
        return closest, wp.vec3d(weights[2], weights[0], weights[1])
    if anchor == 2:
        return closest, wp.vec3d(weights[1], weights[2], weights[0])
    return closest, weights


@wp.func
def closest_point_on_triangle(q: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    """Return the closest point and its (A,B,C) barycentric weights, including for degenerate faces."""
    point, weights = _triangle_witness(wp.vec3d(q), wp.vec3d(a), wp.vec3d(b), wp.vec3d(c))
    return wp.vec3(point), wp.vec3(weights)


@wp.func
def triangle_distance_sq(q: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    """Return float32 squared distance, using double precision for projection and degeneracies."""
    p, va, vb, vc = wp.vec3d(q), wp.vec3d(a), wp.vec3d(b), wp.vec3d(c)
    if _distance_sq(p, va, vb, vc) == wp.float64(0):
        return 0.0
    weights = _closest_weights(p, va, vb, vc)
    return float(wp.length_sq(_residual(p, va, vb, vc, weights)))


@wp.func
def wide_projection(a: wp.vec3, b: wp.vec3, c: wp.vec3):
    # Evaluate once per triangle, outside the raster loop. Large edges lose
    # subvoxel residuals during float32 subtraction. Nearly collinear edges
    # lose the cross product that distinguishes face and segment projections.
    ab, ac = b - a, c - a
    scale_sq = wp.max(wp.length_sq(ab), wp.max(wp.length_sq(ac), wp.length_sq(b - c)))
    if scale_sq == 0.0:
        return False
    if scale_sq > 16777216.0 or scale_sq < 1.0e-12:
        return True
    if a == b or b == c or c == a:
        # Exactly repeated corners describe a segment; no normal cancellation.
        return False
    return wp.length_sq(wp.cross(ab, ac)) <= 1.0e-10 * scale_sq * scale_sq


@wp.func
def raster_distance_sq(q: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, wide: bool):
    if wide:
        return float(_distance_sq(wp.vec3d(q), wp.vec3d(a), wp.vec3d(b), wp.vec3d(c)))
    return _distance_sq(q, a, b, c)


@wp.func
def axes(p: wp.vec3, axis: int):
    if axis == 1:
        return wp.vec3(p[1], p[2], p[0])
    if axis == 2:
        return wp.vec3(p[2], p[0], p[1])
    return p


@wp.func
def unrotate(p: wp.vec3i, axis: int):
    if axis == 1:
        return wp.vec3i(p[2], p[0], p[1])
    if axis == 2:
        return wp.vec3i(p[1], p[2], p[0])
    return p


@wp.func
def strip_frame(a: wp.vec3, b: wp.vec3, c: wp.vec3, w: int):
    span = wp.max(a, wp.max(b, c)) - wp.min(a, wp.min(b, c))
    axis = int(0)
    if span[1] > span[0]:
        axis = 1
    if span[2] > span[axis]:
        axis = 2
    u, v, t = axes(a, axis), axes(b, axis), axes(c, axis)
    # Endpoints of the longest coordinate span define two affine transverse centre lines.
    if u[0] > v[0]:
        swap = u
        u = v
        v = swap
    if v[0] > t[0]:
        swap = v
        v = t
        t = swap
    if u[0] > v[0]:
        swap = u
        u = v
        v = swap
    du = t - u
    sy = du[1] / wp.max(du[0], 1.0e-20)
    sz = du[2] / wp.max(du[0], 1.0e-20)
    ry = v[1] - (u[1] + sy * (v[0] - u[0]))
    rz = v[2] - (u[2] + sz * (v[0] - u[0]))
    # Across a Euclidean w-ball, delta_y - slope*delta_x has magnitude <= w*sqrt(1+slope^2).
    # Round the transverse bounds outwards at the coordinate scale of this triangle.
    rounding = 8.0 * 1.1920929e-7 * wp.max(1.0, wp.max(wp.max(wp.abs(u)), wp.max(wp.max(wp.abs(v)), wp.max(wp.abs(t)))))
    ey = float(w) * wp.sqrt(1.0 + sy * sy) + rounding
    ez = float(w) * wp.sqrt(1.0 + sz * sz) + rounding
    ymin = wp.min(0.0, ry) - ey
    ymax = wp.max(0.0, ry) + ey
    zmin = wp.min(0.0, rz) - ez
    zmax = wp.max(0.0, rz) + ez
    lo, hi = limits(u, v, t, w)
    return axis, u, sy, sz, ymin, ymax, zmin, zmax, lo, hi


@wp.func
def transverse_bounds(
    x: int,
    u: wp.vec3,
    sy: float,
    sz: float,
    ymin: float,
    ymax: float,
    zmin: float,
    zmax: float,
    lo: wp.vec3i,
    hi: wp.vec3i,
):
    cy = u[1] + sy * (float(x) - u[0])
    cz = u[2] + sz * (float(x) - u[0])
    low_y = wp.max(lo[1], int(wp.ceil(cy + ymin)))
    high_y = wp.min(hi[1], int(wp.floor(cy + ymax)))
    low_z = wp.max(lo[2], int(wp.ceil(cz + zmin)))
    high_z = wp.min(hi[2], int(wp.floor(cz + zmax)))
    ny = high_y - low_y + 1
    nz = high_z - low_z + 1
    return low_y, low_z, wp.max(0, ny), wp.max(0, nz)
