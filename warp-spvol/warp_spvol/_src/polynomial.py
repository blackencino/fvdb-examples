# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Interpolating scalar kernels in NanoVDB voxel-center coordinates."""

import warp as wp

from .field import (
    ValueField,
    _cell_floor,
    _cell_origin,
    _in_lattice,
    _outside_cubic_support,
    _read_extended,
    read_value,
)


@wp.func
def sample_nearest(field: ValueField, p: wp.vec3) -> float:
    """Read the nearest voxel center, with halfway coordinates rounded toward positive infinity."""
    if not _in_lattice(p):
        return field.background
    # Adding 0.5 in float32 can change an already integral large coordinate.
    q = _cell_origin(p)
    for axis in range(wp.static(3)):
        if p[axis] - float(q[axis]) >= 0.5:
            q[axis] = q[axis] + 1
    return read_value(field, q)


@wp.func
def _interpolate(v: wp.vec4d, t: wp.float64, cubic: bool):
    half, one = wp.float64(0.5), wp.float64(1.0)
    u = one - t
    if cubic:
        # Hermite basis with a centered derivative at either endpoint.
        weights = wp.vec4d(
            -half * t * u * u,
            u * (one + t - wp.float64(1.5) * t * t),
            t * (half + t * (wp.float64(2) - wp.float64(1.5) * t)),
            -half * u * t * t,
        )
    else:
        weights = wp.vec4d(-half * t * u, u * (one + t), half * t * (one + t), wp.float64(0))
    if wp.isfinite(v):
        # Exact on constants and at either endpoint, including their position adjoints.
        anchor = wp.where(t < half, v[1], v[2])
        return anchor + wp.dot(weights, v - wp.vec4d(anchor))

    # Select exact knots even beside nonfinite neighbors. A constant infinite
    # background can otherwise acquire NaNs from the negative outer weights.
    if t == wp.float64(0) or (v[0] == v[1] and v[1] == v[2] and (not cubic or v[2] == v[3])):
        return v[1]
    if t == one:
        return v[2]
    return wp.dot(weights, v)


@wp.func(inline=False)
def _line(field: ValueField, p: wp.vec3l, t: wp.float64, cubic: bool):
    v = wp.vec4d(0.0)
    for j in range(wp.static(4)):
        if j < 3 or cubic:
            v[j] = wp.float64(_read_extended(field, p + wp.int64(j - 1) * wp.vec3l(0, 0, 1)))
    return _interpolate(v, t, cubic)


@wp.func(inline=False)
def _plane(field: ValueField, p: wp.vec3l, t: wp.vec3d, cubic: bool):
    v = wp.vec4d(0.0)
    for j in range(wp.static(4)):
        if j < 3 or cubic:
            v[j] = _line(field, p + wp.int64(j - 1) * wp.vec3l(0, 1, 0), t[2], cubic)
    return _interpolate(v, t[1], cubic)


@wp.func
def _sample(field: ValueField, p: wp.vec3, cubic: bool):
    x = wp.vec3d(p)
    if _outside_cubic_support(x):
        return field.background
    base = _cell_floor(x)
    t = x - wp.vec3d(base)
    v = wp.vec4d(0.0)
    for j in range(wp.static(4)):
        if j < 3 or cubic:
            v[j] = _plane(field, base + wp.int64(j - 1) * wp.vec3l(1, 0, 0), t, cubic)
    return float(_interpolate(v, t[0], cubic))


@wp.func
def sample_quadratic(field: ValueField, p: wp.vec3) -> float:
    """Interpolate a 3³ stencil with one centered quadratic per axis about floor(p)."""
    return _sample(field, p, False)


@wp.func
def sample_cubic(field: ValueField, p: wp.vec3) -> float:
    """Interpolate a 4³ stencil with centered-slope cubic Hermite polynomials on each axis.

    The result can overshoot the local sample range.
    """
    return _sample(field, p, True)
