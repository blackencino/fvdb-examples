# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Redistance and smooth a narrow-band scalar field on fixed voxel support."""

import math
import operator
from fractions import Fraction
from typing import Any

import warp as wp

from ._array import _check_strides, _float_at_precision
from .grid import Grid
from .neighborhood import neighbor_ranks

# Ordinary float32 stencils can square components in this interval directly.
# The same fast path also serves float64 samples.
_SQUARE_MIN = 2.0**-60
_SQUARE_MAX = 2.0**60
_DIFFERENCE_MAX = 2.0**120


@wp.func
def _face_channel(values: wp.array2d[Any], rank: int, channel: int, missing: Any):
    if rank < 0:
        return missing
    return values[rank, channel]


@wp.func
def _neighbor(values: wp.array[Any], rank: int, missing: Any):
    if rank < 0:
        return missing
    return values[rank]


@wp.func
def _smooth_ghost(center: Any, band: Any):
    if band < type(center)(0):
        return center
    return wp.where(center < type(center)(0), -band, band)


@wp.func
def _smooth_value(center: Any, weight: Any, xm: Any, xp: Any, ym: Any, yp: Any, zm: Any, zp: Any):
    sixth = type(center)(1) / type(center)(6)
    mean = (xm + xp + ym + yp + zm + zp) * sixth
    result = mean
    if weight != type(center)(1):
        result = center + weight * (mean - center)
    if not wp.isfinite(result):
        # Six faces can overflow even on a constant finite field. Scale by a
        # power of two before summing the six differences from the center.
        scale = type(center)(0.0625)
        if weight == type(center)(1):
            result = (xm * scale + xp * scale + ym * scale + yp * scale + zm * scale + zp * scale) * sixth
        else:
            c = center * scale
            delta = (xm * scale - c) + (xp * scale - c) + (ym * scale - c)
            delta += (yp * scale - c) + (zm * scale - c) + (zp * scale - c)
            result = c + weight * (delta * sixth)
        result *= type(center)(16)
    return result


@wp.kernel
def _smooth(
    x: wp.array2d[int],
    y: wp.array2d[int],
    z: wp.array2d[int],
    values: wp.array[Any],
    weight: Any,
    band: Any,
    out: wp.array[Any],
):
    i = wp.tid()
    center = values[i]
    ghost = _smooth_ghost(center, band)
    xm, xp = _neighbor(values, x[i, 0], ghost), _neighbor(values, x[i, 2], ghost)
    ym, yp = _neighbor(values, y[i, 0], ghost), _neighbor(values, y[i, 2], ghost)
    zm, zp = _neighbor(values, z[i, 0], ghost), _neighbor(values, z[i, 2], ghost)
    out[i] = _smooth_value(center, weight, xm, xp, ym, yp, zm, zp)


@wp.kernel
def _smooth_channels(
    x: wp.array2d[int],
    y: wp.array2d[int],
    z: wp.array2d[int],
    values: wp.array2d[Any],
    weight: Any,
    band: Any,
    out: wp.array2d[Any],
):
    i, ch = wp.tid()
    center = values[i, ch]
    ghost = _smooth_ghost(center, band)
    xm, xp = _face_channel(values, x[i, 0], ch, ghost), _face_channel(values, x[i, 2], ch, ghost)
    ym, yp = _face_channel(values, y[i, 0], ch, ghost), _face_channel(values, y[i, 2], ch, ghost)
    zm, zp = _face_channel(values, z[i, 0], ch, ghost), _face_channel(values, z[i, 2], ch, ghost)
    out[i, ch] = _smooth_value(center, weight, xm, xp, ym, yp, zm, zp)


def _face_maps(grid):
    return [neighbor_ranks(grid, kernel_size=shape) for shape in ((3, 1, 1), (1, 3, 1), (1, 1, 3))]


def _validate_samples(grid, samples, *, channels=False):
    device = grid.leaf_coords.device
    if (
        not isinstance(samples, wp.array)
        or samples.ndim not in ((1, 2) if channels else (1,))
        or samples.dtype not in (wp.float32, wp.float64)
        or samples.device != device
        or len(samples) != grid.active_count
    ):
        if channels:
            raise ValueError("samples must contain float32 or float64 rows for active voxels on the grid device")
        raise ValueError("samples must contain one float32 or float64 per active voxel on the grid device")
    _check_strides(samples.shape, samples.dtype, samples.strides)


def _positive_parameter(samples, value, name):
    value = _float_at_precision(value, samples.dtype)
    if not 0 < value < math.inf:
        raise ValueError(f"{name} must be finite and positive at the sample precision")
    return samples.dtype(value)


def _smooth_passes(faces, samples, band, iterations, weights=(0.5, -0.53)):
    current = samples
    kernel = _smooth if samples.ndim == 1 else _smooth_channels
    for _ in range(iterations):
        for weight in weights:
            out = wp.empty_like(current)
            wp.launch(
                kernel, samples.shape, [*faces, current, samples.dtype(weight), band], [out], device=samples.device
            )
            current = out
    return current


def taubin_smooth(grid: Grid, samples: wp.array, half_width: float, iterations: int = 1) -> wp.array:
    """Smooth a scalar in compact active-rank order over a fixed sparse topology.

    Supply finite samples and a positive band in the same distance units.
    Each cycle averages the six face neighbors with weights +0.5 then -0.53.
    A missing neighbor takes the current center's sign and the supplied band
    magnitude, with zero counted as positive. Passes can exceed the band.
    This is the voxel smoothing stage of fVDB 0.6.0's Taubin reinitialization.
    Redistancing is a separate operation. Gradients propagate through the
    active values with the missing-neighbor signs fixed on each pass.
    """
    _validate_samples(grid, samples)
    band = _positive_parameter(samples, half_width, "half_width")
    iterations = operator.index(iterations)
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    if iterations == 0 or not len(samples):
        return samples
    return _smooth_passes(_face_maps(grid), samples, band, iterations)


def laplacian_smooth(
    grid: Grid, samples: wp.array, *, iterations: int = 1, taubin: bool = False, boundary_value: float | None = None
) -> wp.array:
    """Apply the six-face umbrella Laplacian to compact scalar or multichannel rows.

    A missing face takes the current center value (zero flux) or the center's
    sign times an explicit nonnegative boundary magnitude. Each iteration
    replaces samples by the face mean, or applies the weights +0.5 then -0.53
    when taubin is true. Channels are independent. Topology stays fixed.
    """
    _validate_samples(grid, samples, channels=True)
    boundary = -1 if boundary_value is None else _float_at_precision(boundary_value, samples.dtype)
    if boundary_value is not None and not 0 <= boundary < math.inf:
        raise ValueError("boundary_value must be finite and nonnegative at the sample precision")
    band = samples.dtype(boundary)
    iterations = operator.index(iterations)
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    if iterations == 0 or not samples.size:
        return wp.clone(samples)
    return _smooth_passes(_face_maps(grid), samples, band, iterations, (0.5, -0.53) if taubin else (1.0,))


@wp.func
def _face_difference(ranks: wp.array2d[int], i: int, values: wp.array[Any], missing: Any):
    half = type(missing)(0.5)
    return half * _neighbor(values, ranks[i, 2], missing) - half * _neighbor(values, ranks[i, 0], missing)


@wp.func
def _peng_sign(
    x: wp.array2d[int], y: wp.array2d[int], z: wp.array2d[int], values: wp.array[Any], i: int, band: Any, epsilon: Any
):
    c = values[i]
    missing = wp.where(c < type(c)(0), -band, band)
    # Voxel spacing cancels in h times each centered difference.
    dx, dy, dz = (
        _face_difference(x, i, values, missing),
        _face_difference(y, i, values, missing),
        _face_difference(z, i, values, missing),
    )
    m = wp.max(epsilon, wp.max(wp.max(wp.abs(dx), wp.abs(dy)), wp.max(wp.abs(dz), wp.abs(c))))
    if m > type(c)(_SQUARE_MAX) or (m > type(c)(0) and m < type(c)(_SQUARE_MIN)):
        eps = epsilon / m
        a, b, d, f = dx / m, dy / m, dz / m, c / m
        return f / wp.sqrt(f * f + (a * a + b * b + d * d) + eps * eps)
    if m == type(c)(0):
        return type(c)(0)
    return c / wp.sqrt(c * c + (dx * dx + dy * dy + dz * dz) + epsilon * epsilon)


@wp.kernel
def _peng(
    x: wp.array2d[int], y: wp.array2d[int], z: wp.array2d[int], values: wp.array[Any], band: Any, sign: wp.array[Any]
):
    i = wp.tid()
    sign[i] = _peng_sign(x, y, z, values, i, band, type(band)(1e-6))


@wp.func
def _upwind_neighbor(ranks: wp.array2d[int], i: int, values: wp.array[Any], c: Any, missing: Any, sign: Any):
    left, right = _neighbor(values, ranks[i, 0], missing), _neighbor(values, ranks[i, 2], missing)
    # Continue zero to the positive side, consistently with its missing-neighbor
    # value. The zero sign freezes the forward update under either convention.
    if sign >= type(c)(0):
        return wp.min(c, wp.min(left, right))
    return wp.max(c, wp.max(left, right))


@wp.func
def _length(x: Any, y: Any, z: Any):
    m = wp.max(wp.abs(x), wp.max(wp.abs(y), wp.abs(z)))
    if m == type(x)(0):
        return type(x)(0)
    if m > type(x)(_SQUARE_MAX) or m < type(x)(_SQUARE_MIN):
        a, b, c = x / m, y / m, z / m
        return m * wp.sqrt(a * a + b * b + c * c)
    return wp.sqrt(x * x + y * y + z * z)


@wp.func
def _anchor_axis(ranks: wp.array2d[int], values: wp.array[Any], row: int, center: wp.float64):
    left, right = int(ranks[row, 0]), int(ranks[row, 2])
    lo, hi = center, center
    if left >= 0:
        lo = wp.float64(values[left])
    if right >= 0:
        hi = wp.float64(values[right])
    # Scale before subtracting only at magnitudes where opposite float64
    # endpoints could overflow. Strict crossings use the original signs.
    scale = wp.float64(1)
    if wp.max(wp.abs(center), wp.max(wp.abs(lo), wp.abs(hi))) > wp.float64(1.0e300):
        scale = wp.float64(0.125)
    back, front = wp.abs(scale * center - scale * lo), wp.abs(scale * hi - scale * center)
    largest = wp.max(back, front)
    directional = largest
    if left >= 0 and right >= 0:
        directional = wp.float64(0.5) * wp.abs(scale * hi - scale * lo)
    # Strict opposite signs exclude exactly-zero gap markers.
    crossing = wp.float64(-1)
    neighbor = int(-1)
    if (center < wp.float64(0) and lo > wp.float64(0)) or (center > wp.float64(0) and lo < wp.float64(0)):
        crossing, neighbor = back, left
    if (
        (center < wp.float64(0) and hi > wp.float64(0)) or (center > wp.float64(0) and hi < wp.float64(0))
    ) and front > crossing:
        crossing, neighbor = front, right
    return directional, largest, crossing, neighbor, scale


@wp.func
def _anchor_info(
    x: wp.array2d[int], y: wp.array2d[int], z: wp.array2d[int], values: wp.array[Any], i: int, spacing: Any
):
    c = wp.float64(values[i])
    gx, dx, sx, peer, ax = _anchor_axis(x, values, i, c)
    gy, dy, sy, py, ay = _anchor_axis(y, values, i, c)
    gz, dz, sz, pz, az = _anchor_axis(z, values, i, c)
    scale = wp.min(ax, wp.min(ay, az))
    rx, ry, rz = scale / ax, scale / ay, scale / az
    sx, sy, sz = sx * rx, sy * ry, sz * rz
    if sy > sx:
        sx, peer = sy, py
    if sz > sx:
        peer = pz
    largest = wp.max(wp.max(dx * rx, dy * ry), wp.max(dz * rz, wp.float64(spacing) * wp.float64(1e-6) * scale))
    return wp.max(largest, _length(gx * rx, gy * ry, gz * rz)), peer, scale


@wp.kernel
def _freeze_subcell(
    x: wp.array2d[int],
    y: wp.array2d[int],
    z: wp.array2d[int],
    values: wp.array[Any],
    spacing: Any,
    band: Any,
    frozen: wp.array[Any],
    interface: wp.array[bool],
):
    i = wp.tid()
    denominator, peer, scale = _anchor_info(x, y, z, values, i, spacing)
    interface[i] = peer >= 0
    if peer >= 0:
        other, _, other_scale = _anchor_info(x, y, z, values, peer, spacing)
        common = wp.min(scale, other_scale)
        shared = wp.max(denominator * (common / scale), other * (common / other_scale))
        h, c = wp.float64(spacing), wp.float64(values[i])
        # Divide the larger factor before multiplying. The regularizer bounds
        # h/denominator, and a crossing bounds |c|/denominator by one.
        distance = c * ((h * common) / shared)
        if wp.abs(c) > h:
            distance = h * ((c * common) / shared)
        frozen[i] = type(band)(distance)
    else:
        frozen[i] = _peng_sign(x, y, z, values, i, band, type(band)(1e-5) * spacing)


@wp.kernel
def _advance(
    x: wp.array2d[int],
    y: wp.array2d[int],
    z: wp.array2d[int],
    values: wp.array[Any],
    base: wp.array[Any],
    sign: wp.array[Any],
    first_rhs: wp.array[Any],
    interface: wp.array[bool],
    spacing: Any,
    band: Any,
    stage: int,
    out: wp.array[Any],
):
    i = wp.tid()
    c, s = values[i], sign[i]
    subcell = interface.shape[0] > 0 and interface[i]
    a, b, d = type(band)(c), type(band)(c), type(band)(c)
    if not subcell:
        missing = wp.where(s < type(c)(0), -band, band)
        a = _upwind_neighbor(x, i, values, c, missing, s)
        b = _upwind_neighbor(y, i, values, c, missing, s)
        d = _upwind_neighbor(z, i, values, c, missing, s)
    # Work in units of distance: h (1 - |grad phi|) = h - |upwind differences|.
    # Large opposite faces can differ by more than the greatest finite scalar.
    magnitude = wp.max(wp.max(wp.abs(a), wp.abs(b)), wp.max(wp.abs(d), wp.abs(c)))
    if stage == 2:
        magnitude = wp.max(magnitude, wp.abs(first_rhs[i]))
    q = type(c)(1)
    if wp.max(magnitude, wp.max(band, spacing)) > type(c)(_DIFFERENCE_MAX):
        q = type(c)(0.125)
    center = q * c
    k = q * s - center
    if not subcell:
        k = s * (q * spacing - _length(center - q * a, center - q * b, center - q * d))
    step = type(c)(0.4)
    v = center + step * k
    if stage == 1:
        # Heun needs its first slope even if the Euler predictor gets clipped.
        # Save one eighth of the distance increment so an extreme unscaled
        # difference between two finite values remains representable.
        first_rhs[i] = k * (type(c)(0.125) / q)
    elif stage == 2:
        v = q * base[i] + (type(c)(0.5) * step) * (first_rhs[i] * (type(c)(8) * q) + k)
    elif stage == 3:
        v = type(c)(0.75) * (q * base[i]) + type(c)(0.25) * center + (type(c)(0.25) * step) * k
    elif stage == 4:
        third = type(c)(1) / type(c)(3)
        two_thirds = type(c)(2) / type(c)(3)
        v = third * (q * base[i]) + two_thirds * center + (two_thirds * step) * k
    elif stage == 5:
        # In SSP form the Heun correction uses the clipped predictor.
        v = type(c)(0.5) * (q * base[i]) + type(c)(0.5) * center + (type(c)(0.5) * step) * k
    limit = band * q
    if q != type(c)(1) and wp.abs(v) > limit:
        # Even a subnormal band has two representable endpoints if scaling the
        # field for a wide input reduced the internal limit to zero.
        out[i] = wp.where(v < type(c)(0), -band, band)
    else:
        out[i] = wp.clamp(v, -limit, limit) / q


def _march(faces, values, band, spacing, iterations, order, *, subcell=False):
    n = len(values)
    frozen = wp.empty_like(values)
    interface = wp.empty(n if subcell else 0, bool, device=values.device)
    if subcell:
        wp.launch(_freeze_subcell, n, [*faces, values, spacing, band], [frozen, interface], device=values.device)
    else:
        wp.launch(_peng, n, [*faces, values, band], [frozen], device=values.device)
    # Euler, Heun predictor/corrector, and three Shu-Osher stages respectively.
    stages = {1: (0,), 2: ((0, 5) if subcell else (1, 2)), 3: (0, 3, 4)}[order]
    unused = wp.empty(0, values.dtype, device=values.device)
    for _ in range(iterations):
        base = values
        first_rhs = wp.empty_like(values) if order == 2 and not subcell else unused
        for stage in stages:
            out = wp.empty_like(values)
            wp.launch(
                _advance,
                n,
                [*faces, values, base, frozen, first_rhs, interface, spacing, band, stage],
                [out],
                device=values.device,
            )
            values = out
    return values


def redistance(
    grid: Grid,
    samples: wp.array,
    half_width: float,
    *,
    voxel_size: float = 1.0,
    iterations: int = 6,
    order: int = 3,
    smooth: int = 0,
) -> wp.array:
    """Redistance scalar samples on fixed active ranks with clipped Euler, Heun or SSPRK3 steps.

    This recipe follows the numerical stages of fVDB 0.6.0. Samples and
    half_width are in physical distance units. Voxel spacing is isotropic.
    Each step uses a six-face Godunov flux and a time step of 0.4 times the spacing.
    The Peng sign is frozen for each march and supplies the sign of missing neighbors.
    Optional Taubin cycles run after the initial iterations, followed by max(4, smooth)
    redistancing steps with a newly evaluated sign. A Warp Tape records the selected
    computations, including both sign evaluations and each smoothing pass.
    At zero, the ghost and upwind choices both continue to the positive side.
    Ties and clipping endpoints follow the selected branch. The unsaturated
    smoothing passes must remain representable in the sample precision.
    """
    _validate_samples(grid, samples)
    band = _positive_parameter(samples, half_width, "half_width")
    spacing = _positive_parameter(samples, voxel_size, "voxel_size")
    iterations, order, smooth = operator.index(iterations), operator.index(order), operator.index(smooth)
    if iterations < 1 or order not in (1, 2, 3) or smooth < 0:
        raise ValueError("expected positive iterations, order 1, 2 or 3 and nonnegative smooth")
    if not len(samples):
        return samples
    faces = _face_maps(grid)
    values = _march(faces, samples, band, spacing, iterations, order)
    if smooth:
        values = _smooth_passes(faces, values, band, smooth)
        values = _march(faces, values, band, spacing, max(4, smooth), order)
    return values


def subcell_redistance(
    grid: Grid,
    samples: wp.array,
    band: int = 3,
    *,
    voxel_size: float = 1.0,
    iterations: int | None = None,
    order: int = 1,
) -> wp.array:
    """Redistance with the fixed-support interface anchors used by fVDB 0.7.0.

    Band is an integer half-width in voxels. Finite samples and isotropic
    voxel_size use world distance units. Across each site's steepest strict
    crossing, both local stencils contribute to its anchor denominator. Other sites
    use the frozen Peng sign and Godunov update. Tape differentiates the chosen
    neighbors and RK stages while sign classifications and topology stay fixed.
    """
    _validate_samples(grid, samples)
    band, order = operator.index(band), operator.index(order)
    iterations = max(20, 6 * band) if iterations is None else operator.index(iterations)
    if band < 1 or iterations < 1 or order not in (1, 2, 3):
        raise ValueError("expected positive band and iterations, and order 1, 2 or 3")
    spacing = _positive_parameter(samples, voxel_size, "voxel_size")
    # Round the exact integer count times the dyadic spacing directly to the
    # sample significand. Rounding through binary64 can overflow at a binary32 tie.
    numerator, denominator = spacing.value.as_integer_ratio()
    numerator *= band
    shift = max(0, numerator.bit_length() - (24 if samples.dtype == wp.float32 else 53))
    mantissa = round(Fraction(numerator, 1 << shift))
    try:
        width = math.ldexp(mantissa, shift + 1 - denominator.bit_length())
    except OverflowError:
        width = math.inf
    width = _positive_parameter(samples, width, "band * voxel_size")
    if not len(samples):
        return samples
    return _march(_face_maps(grid), samples, width, spacing, iterations, order, subcell=True)
