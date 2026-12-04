# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Subdivide occupied ray intervals in the original ray parameter."""

import math

import warp as wp

from ._array import _check_strides, _scan_total
from .rays import RaySegments, occupied_intervals


@wp.struct
class _RayBound:
    scalar: wp.float64
    per_ray: wp.array[wp.float64]


@wp.func
def _bound_at(bound: _RayBound, ray: int):
    if bound.per_ray.shape[0]:
        return bound.per_ray[ray]
    return bound.scalar


@wp.kernel(enable_backward=False)
def _validate_windows(near: _RayBound, far: _RayBound, invalid: wp.array[int]):
    i = wp.tid()
    lo, hi = _bound_at(near, i), _bound_at(far, i)
    if not wp.isfinite(lo) or lo < wp.float64(0) or not hi > lo:
        wp.atomic_or(invalid, 0, 1)


def _make_bound(value, n, device):
    bound = _RayBound()
    if isinstance(value, wp.array):
        if value.shape != (n,) or value.dtype != wp.float64 or value.device != device:
            raise ValueError("expected one float64 bound per ray on the path device")
        _check_strides(value.shape, value.dtype, value.strides)
        bound.per_ray = value
    else:
        bound.scalar = float(value)
    return bound


@wp.func
def _bin(t: wp.float64, step: wp.float64):
    k = wp.int64(wp.floor(t / step))
    # Multiplication rounds the actual boundary used by the fill pass. At an
    # adjacent float, rounding the division alone can assign the wrong bin.
    if wp.float64(k) * step > t:
        k -= wp.int64(1)
    elif k < wp.int64(9007199254740992) and wp.float64(k + wp.int64(1)) * step <= t:
        k += wp.int64(1)
    return k


def _make_subdivide(fill):
    @wp.kernel(enable_backward=False)
    def subdivide(
        offsets: wp.array[wp.int64],
        intervals: wp.array[wp.vec2d],
        lower: _RayBound,
        upper: _RayBound,
        step: wp.float64,
        limit: wp.float64,
        counts: wp.array[wp.int64],
        output_offsets: wp.array[wp.int64],
        samples: wp.array[wp.vec2d],
    ):
        ray = wp.tid()
        near, far = _bound_at(lower, ray), _bound_at(upper, ray)
        count = wp.int64(0)
        for i in range(int(offsets[ray]), int(offsets[ray + 1])):
            span = intervals[i]
            lo, hi = wp.max(near, span[0]), wp.min(far, span[1])
            if lo >= hi:
                continue
            if hi > limit:
                # All bin numbers below the limit are exactly representable
                # and adjacent rounded bin boundaries stay strictly ordered.
                count = wp.int64(2147483648)
                break
            first, last = _bin(lo, step), _bin(hi, step)
            n = last - first + wp.int64(hi > wp.float64(last) * step)
            if count + n > wp.int64(2147483647):
                count = wp.int64(2147483648)
                break
            if wp.static(fill):
                start = int(output_offsets[ray] + count)
                for j in range(int(n)):
                    k = first + wp.int64(j)
                    a = wp.max(lo, wp.float64(k) * step)
                    b = wp.min(hi, wp.float64(k + wp.int64(1)) * step)
                    samples[start + j] = wp.vec2d(a, b)
            count += n
        if wp.static(not fill):
            counts[ray] = count

    return subdivide


_count = _make_subdivide(False)
_fill = _make_subdivide(True)


@wp.func
def _cone_width(t: wp.float64, angle: wp.float64, minimum: wp.float64):
    return wp.max(minimum, wp.min(t * angle, wp.float64(1e10)))


@wp.func
def _align_run(lo: wp.float64, t: wp.float64, width: wp.float64, nearest: bool):
    # Signed remainders avoid overflowing a bin number when the span is far away.
    r = wp.mod(lo - t, width)
    if r == wp.float64(0):
        return lo
    forward = wp.where(r > wp.float64(0), width - r, -r)
    backward = wp.where(r > wp.float64(0), r, width + r)
    if nearest and backward < forward:
        return lo - backward
    return lo + forward


def _make_run_subdivide(fill, midpoint):
    @wp.kernel(enable_backward=False)
    def subdivide(
        offsets: wp.array[wp.int64],
        intervals: wp.array[wp.vec2d],
        lower: _RayBound,
        upper: _RayBound,
        minimum: wp.float64,
        angle: wp.float64,
        counts: wp.array[wp.int64],
        output_offsets: wp.array[wp.int64],
        samples: wp.array[wp.vec2d],
    ):
        ray = wp.tid()
        near, far = _bound_at(lower, ray), _bound_at(upper, ray)
        count = wp.int64(0)
        ceiling = wp.int64(2147483647)
        t = near
        width = _cone_width(t, angle, minimum)
        for i in range(int(offsets[ray]), int(offsets[ray + 1])):
            span = intervals[i]
            lo, hi = wp.max(near, span[0]), wp.min(far, span[1])
            if lo >= hi:
                continue
            t = _align_run(lo, t, width, wp.static(midpoint))
            if wp.static(midpoint):
                # Full-bin quadrature recomputes the width at the aligned start.
                width = _cone_width(t, angle, minimum)
            if t < hi:
                # Rounded additions can advance by at most the requested width
                # plus an ULP. Check very large counts before entering the loop.
                largest = wp.max(width, _cone_width(hi, angle, minimum))
                max_advance = largest + hi * wp.float64(2.220446049250313e-16)
                # The last full bin can straddle hi without its midpoint qualifying.
                allowance = ceiling - count + wp.int64(wp.static(int(midpoint)))
                if (hi - t) / max_advance > wp.float64(allowance):
                    count = ceiling + wp.int64(1)
                    break
            if wp.static(midpoint):
                while t < hi:
                    end = t + width
                    if wp.isfinite(end):
                        # Compare endpoint distances so an unrepresentable midpoint
                        # between adjacent doubles cannot round onto an excluded face.
                        if lo - t > end - lo or hi - t <= end - hi:
                            break
                    else:
                        center = t + wp.float64(0.5) * width
                        if center < lo or center >= hi:
                            break
                    if end <= t or not wp.isfinite(end) or count == ceiling:
                        count = ceiling + wp.int64(1)
                        break
                    if wp.static(fill):
                        samples[int(output_offsets[ray] + count)] = wp.vec2d(t, end)
                    count += wp.int64(1)
                    t = end
                    width = _cone_width(t, angle, minimum)
            else:
                while lo < hi:
                    end = wp.min(hi, t)
                    if lo == t:
                        end = wp.min(hi, t + width)
                        if end < hi:
                            t = end
                            width = _cone_width(t, angle, minimum)
                    if end <= lo or count == ceiling:
                        count = ceiling + wp.int64(1)
                        break
                    if wp.static(fill):
                        samples[int(output_offsets[ray] + count)] = wp.vec2d(lo, end)
                    count += wp.int64(1)
                    lo = end
            if count > ceiling:
                break
        if wp.static(not fill):
            counts[ray] = count

    return subdivide


_count_cone = _make_run_subdivide(False, False)
_fill_cone = _make_run_subdivide(True, False)
_count_midpoint = _make_run_subdivide(False, True)
_fill_midpoint = _make_run_subdivide(True, True)


def uniform_ray_samples(
    rows: RaySegments,
    step_size: float,
    *,
    t_min: float | wp.array = 0.0,
    t_max: float | wp.array = math.inf,
    cone_angle: float = 0.0,
    mode: str = "clipped",
) -> tuple[wp.array, wp.array]:
    """Return CSR (int64 offsets, vec2d parameter intervals) for quadrature on occupied rays.

    In "clipped" mode, each sample lies inside one occupied run and the ray's
    [t_min, t_max) window. Every positive-length partial bin is preserved,
    including separate runs in the same bin. With constant steps the bins have
    a common zero origin. A positive cone angle starts the schedule at t_min.

    In "midpoint" mode, start the schedule at t_min even for constant steps.
    Align the first bin start of each run to the nearest boundary of the previous
    step, choosing the later start at a tie. Emit full bins while their midpoints
    lie in the run and window. A full bin can cross a run edge or the far bound.
    This is the full-bin rule of fVDB's include_end_segments=False.

    Either bound can be a scalar or one float64 value per ray on the same device.
    The width is at least step_size and grows with t * cone_angle up to 1e10.
    Arithmetic is float64; fVDB v0.6.0 uses float32 cone widths even for double rays.
    Times are distances for unit directions. Midpoints are a + (b-a)/2.
    The sample schedule is discrete; downstream density/color evaluations on it
    support ordinary Warp Tape derivatives.
    """
    if mode not in ("clipped", "midpoint"):
        raise ValueError("mode must be 'clipped' or 'midpoint'")
    if not math.isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be positive and finite")
    if not math.isfinite(cone_angle) or cone_angle < 0:
        raise ValueError("cone_angle must be finite and nonnegative")
    device = rows.offsets.device
    n = len(rows.offsets) - 1
    near, far = _make_bound(t_min, n, device), _make_bound(t_max, n, device)
    if not isinstance(t_min, wp.array) and (not math.isfinite(near.scalar) or near.scalar < 0):
        raise ValueError("expected a finite nonnegative t_min")
    if not isinstance(t_max, wp.array) and not far.scalar > 0:
        raise ValueError("expected a positive t_max")
    if isinstance(t_min, wp.array) or isinstance(t_max, wp.array):
        if n:
            invalid = wp.zeros(1, int, device=device)
            wp.launch(_validate_windows, n, [near, far, invalid], device=device, record_tape=False)
            if invalid.numpy()[0]:
                raise ValueError("expected 0 <= t_min < t_max for every ray")
    elif not far.scalar > near.scalar:
        raise ValueError("expected 0 <= t_min < t_max")
    offsets, intervals = occupied_intervals(rows)
    counts = wp.zeros(n + 1, wp.int64, device=device)
    if not len(intervals):
        return counts, wp.empty(0, wp.vec2d, device=device)
    if mode == "midpoint":
        parameter, count, fill = cone_angle, _count_midpoint, _fill_midpoint
    elif cone_angle:
        parameter, count, fill = cone_angle, _count_cone, _fill_cone
    else:
        # Beyond this power of two the lattice step can be smaller than one
        # binary64 ULP. The last boundary at the limit is still usable.
        exponent = math.frexp(step_size)[1] + 52
        parameter = math.ldexp(1.0, exponent) if exponent < 1024 else math.inf
        count, fill = _count, _fill
    args = [offsets, intervals, near, far, step_size, parameter]
    wp.launch(count, n, [*args, counts, None, None], device=device, record_tape=False)
    output_offsets, size = _scan_total(counts)
    if size >= 2**31:
        raise ValueError("ray samples exceed array capacity or binary64 time resolution; increase step_size")
    samples = wp.empty(size, wp.vec2d, device=device)
    if size:
        wp.launch(fill, n, [*args, None, output_offsets, samples], device=device, record_tape=False)
    return output_offsets, samples
