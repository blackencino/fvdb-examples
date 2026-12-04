# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Finite differences and implicit surface geometry on scalar value fields."""

import warp as wp

from ._arithmetic import product_error, sum_error
from .field import ValueField, _read_slot
from .grid import _corner_address, voxel_address

_ZERO = wp.constant(wp.float64(0.0))
_SPECTRAL_TOLERANCE = wp.constant(wp.float64(16.0 * 2.220446049250313e-16))


@wp.struct
class FaceStencil:
    """Center value and its two face neighbors along each index axis."""

    center: wp.float32
    minus: wp.vec3
    plus: wp.vec3


@wp.func
def _face_stencil(field: ValueField, p: wp.vec3i, slot: int):
    minus = wp.vec3(field.background)
    plus = wp.vec3(field.background)
    for axis in range(wp.static(3)):
        d = wp.vec3i(0)
        d[axis] = 1
        minus[axis] = _read_slot(field, p - d, _corner_address(field.grid, p, slot, -d))
        plus[axis] = _read_slot(field, p + d, _corner_address(field.grid, p, slot, d))
    return FaceStencil(_read_slot(field, p, slot), minus, plus)


@wp.func
def face_stencil(field: ValueField, p: wp.vec3i) -> FaceStencil:
    """Read a seven-point stencil, resolving inactive samples through the field background."""
    return _face_stencil(field, p, voxel_address(field.grid, p))


@wp.func
def _first_differences(s: FaceStencil):
    return wp.float64(0.5) * (wp.vec3d(s.plus) - wp.vec3d(s.minus))


@wp.func
def _second_differences(s: FaceStencil):
    plus = wp.vec3d(s.plus)
    minus = wp.vec3d(s.minus)
    pairs = plus + minus
    second = pairs - wp.vec3d(wp.float64(2) * wp.float64(s.center))
    for axis in range(wp.static(3)):
        second[axis] += sum_error(plus[axis], minus[axis], pairs[axis])
    return second


@wp.func
def stencil_gradient(s: FaceStencil) -> wp.vec3:
    """Return the centered gradient in index space. For isotropic voxels of width h, divide by h."""
    return wp.vec3(_first_differences(s))


@wp.func
def stencil_laplacian(s: FaceStencil) -> float:
    """Return the centered Laplacian in index space. For isotropic voxels of width h, divide by h squared."""
    second = _second_differences(s)
    return float(second[0] + second[1] + second[2])


@wp.func
def stencil_intersects(s: FaceStencil, isovalue: float = 0.0) -> bool:
    """Classify each sample by value < isovalue and detect a differing face neighbor."""
    inside = s.center < isovalue
    for axis in range(wp.static(3)):
        if (s.minus[axis] < isovalue) != inside or (s.plus[axis] < isovalue) != inside:
            return True
    return False


@wp.func
def _neighbor_value(field: ValueField, p: wp.vec3i, slot: int, offset: wp.vec3i):
    return wp.float64(_read_slot(field, p + offset, _corner_address(field.grid, p, slot, offset)))


@wp.func
def _weno_smoothness(second: wp.float64, first: wp.float64):
    return (
        (wp.float64(13.0) / wp.float64(12.0)) * second * second + wp.float64(0.25) * first * first + wp.float64(1.0e-6)
    )


@wp.func
def _weno5(a: wp.float64, b: wp.float64, c: wp.float64, d: wp.float64, e: wp.float64):
    # Jiang-Shu smoothness indicators and the linear weights (1, 6, 3)/10.
    beta0 = _weno_smoothness(a - wp.float64(2.0) * b + c, a - wp.float64(4.0) * b + wp.float64(3.0) * c)
    beta1 = _weno_smoothness(b - wp.float64(2.0) * c + d, b - d)
    beta2 = _weno_smoothness(c - wp.float64(2.0) * d + e, wp.float64(3.0) * c - wp.float64(4.0) * d + e)
    # The common scale cancels in normalization and keeps its denominator
    # bounded away from zero even for differences near the float32 limit.
    scale = wp.min(beta0, wp.min(beta1, beta2))
    r0 = scale / beta0
    r1 = scale / beta1
    r2 = scale / beta2
    w0 = r0 * r0
    w1 = wp.float64(6.0) * r1 * r1
    w2 = wp.float64(3.0) * r2 * r2
    q0 = wp.float64(2.0) * a - wp.float64(7.0) * b + wp.float64(11.0) * c
    q1 = -b + wp.float64(5.0) * c + wp.float64(2.0) * d
    q2 = wp.float64(2.0) * c + wp.float64(5.0) * d - e
    return (w0 * q0 + w1 * q1 + w2 * q2) / (wp.float64(6.0) * (w0 + w1 + w2))


@wp.func
def weno5_derivatives(field: ValueField, p: wp.vec3i):
    """Return backward and forward WENO5 derivatives on the three index axes.

    The 19-point Hamilton-Jacobi stencil reads finite scalar samples up to
    three voxels from p. Inactive neighbors use the field's signed background.
    A velocity component greater than zero uses the backward derivative.
    For physical derivatives divide each component by its voxel spacing.
    Smoothness weights use epsilon 1e-6 on differences in the supplied units.
    """
    slot = voxel_address(field.grid, p)
    center = wp.float64(_read_slot(field, p, slot))
    backward = wp.vec3d()
    forward = wp.vec3d()
    for axis in range(wp.static(3)):
        step = wp.vec3i()
        step[axis] = 1
        m3 = _neighbor_value(field, p, slot, -3 * step)
        m2 = _neighbor_value(field, p, slot, -2 * step)
        m1 = _neighbor_value(field, p, slot, -step)
        p1 = _neighbor_value(field, p, slot, step)
        p2 = _neighbor_value(field, p, slot, 2 * step)
        p3 = _neighbor_value(field, p, slot, 3 * step)
        a, b, c = m2 - m3, m1 - m2, center - m1
        d, e, f = p1 - center, p2 - p1, p3 - p2
        backward[axis] = _weno5(a, b, c, d, e)
        forward[axis] = _weno5(f, e, d, c, b)
    return backward, forward


@wp.func
def godunov_norm_squared(backward: wp.vec3d, forward: wp.vec3d, outside: bool) -> wp.float64:
    """Return the upwind squared gradient norm for outward or inward normal motion.

    Equal opposing nonzero slopes form a kink; Tape follows one selected slope.
    """
    sign = wp.where(outside, wp.float64(1.0), wp.float64(-1.0))
    result = wp.float64(0.0)
    for axis in range(wp.static(3)):
        slope = wp.max(wp.float64(0.0), wp.max(sign * backward[axis], -sign * forward[axis]))
        result += slope * slope
    return result


@wp.func
def _mixed_difference(field: ValueField, p: wp.vec3i, slot: int, a: wp.vec3i, b: wp.vec3i):
    pp = _neighbor_value(field, p, slot, a + b)
    mm = _neighbor_value(field, p, slot, -a - b)
    pm = _neighbor_value(field, p, slot, a - b)
    mp = _neighbor_value(field, p, slot, b - a)
    positive = pp + mm
    negative = pm + mp
    residual = sum_error(pp, mm, positive) - sum_error(pm, mp, negative)
    return wp.float64(0.25) * ((positive - negative) + residual)


@wp.func
def field_derivatives(field: ValueField, p: wp.vec3i):
    """Return the centered vec3d gradient and symmetric mat33d Hessian in voxel units.

    Nineteen field reads include the six faces and twelve edge neighbors.
    For isotropic voxels of width h, divide the gradient by h and Hessian by h squared
    before computing curvatures in physical units.
    """
    slot = voxel_address(field.grid, p)
    faces = _face_stencil(field, p, slot)
    diagonal = _second_differences(faces)
    x = wp.vec3i(1, 0, 0)
    y = wp.vec3i(0, 1, 0)
    z = wp.vec3i(0, 0, 1)
    xy = _mixed_difference(field, p, slot, x, y)
    yz = _mixed_difference(field, p, slot, y, z)
    xz = _mixed_difference(field, p, slot, x, z)
    return _first_differences(faces), wp.mat33d(diagonal[0], xy, xz, xy, diagonal[1], yz, xz, yz, diagonal[2])


@wp.struct
class SurfaceCurvatures:
    """Oriented mean, Gaussian and sorted principal curvatures of an implicit surface."""

    mean: wp.float64
    gaussian: wp.float64
    minimum: wp.float64
    maximum: wp.float64


@wp.func
def _tangent_determinant(a: wp.float64, b: wp.float64, c: wp.float64):
    ac = a * c
    bb = b * b
    result = ac - bb
    if ac > wp.float64(0.0) and wp.abs(result) <= wp.float64(1.0e-6) * bb:
        result += product_error(a, c, ac) - product_error(b, b, bb)
    return result


@wp.func
def surface_curvatures(gradient: wp.vec3d, hessian: wp.mat33d, min_gradient: wp.float64 = _ZERO) -> SurfaceCurvatures:
    """Compute curvature relative to the normal toward increasing field values.

    Supply a symmetric Hessian in the same coordinate system as the gradient.
    A negative-inside sphere has positive mean curvature equal to 1/r. The
    sum of the principal curvatures equals twice the mean, as used by
    mean_curvature_flow before its small-gradient regularization. When the
    gradient vanishes or its length is at most min_gradient, outputs and their
    adjoints are zero. A principal pair indistinguishable at float64 roundoff
    uses the mean for both values and their derivatives. Individual derivatives
    at a repeated eigenvalue are undefined.
    """
    result = SurfaceCurvatures()
    scale = wp.max(wp.abs(gradient))
    if scale == wp.float64(0.0):
        return result
    normalized = gradient / scale
    length = wp.length(normalized)
    if scale <= min_gradient / length:
        return result
    normal = normalized / length
    # Restrict the Hessian to an orthonormal tangent frame. Choosing the least
    # aligned axis keeps the cross product bounded away from zero.
    axis = wp.vec3d(0.0)
    axis[int(wp.argmin(wp.abs(normal)))] = wp.float64(1.0)
    u = wp.normalize(wp.cross(normal, axis))
    v = wp.cross(normal, u)
    scaled_hessian = (hessian / scale) / length
    hu = scaled_hessian * u
    hv = scaled_hessian * v
    a, b, c = wp.dot(u, hu), wp.dot(u, hv), wp.dot(v, hv)
    mean = wp.float64(0.5) * (a + c)
    gaussian = _tangent_determinant(a, b, c)
    half_difference = wp.float64(0.5) * (a - c)
    low = mean
    high = mean
    anisotropy = wp.max(wp.abs(half_difference), wp.abs(b))
    diagonal_scale = wp.max(wp.abs(a), wp.abs(c))
    if anisotropy > _SPECTRAL_TOLERANCE * diagonal_scale:
        spread = anisotropy * wp.length(wp.vec2d(half_difference, b) / anisotropy)
        # Recover the smaller-magnitude eigenvalue from the determinant when
        # subtracting the spread from the mean would cancel its significant bits.
        if mean < wp.float64(0.0):
            low = mean - spread
            high = gaussian / low
        else:
            high = mean + spread
            low = gaussian / high
    return SurfaceCurvatures(mean, gaussian, low, high)
