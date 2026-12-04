# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Hierarchical ray traversal and piecewise-constant transport in voxel coordinates."""

from operator import index
from typing import Any

import warp as wp
from warp.utils import array_scan

from ._arithmetic import product_error
from ._array import _check_strides, _scan_total
from .field import IndexMap, row_from_rank
from .grid import Grid, probe_extent, rank_from_address

_DOUBLE_MAX = wp.constant(wp.float64(1.7976931348623157e308))
_UNIT_TIME_LIMIT = wp.constant(wp.float64(9007199254740992.0))
_RAY_PRECISION_ERROR = "float64 ray times cannot resolve voxel crossings; recenter the origin or rescale the direction"


@wp.struct
class RaySegments:
    """CSR intersections with active voxels. Times parameterize origin + time * direction."""

    offsets: wp.array[wp.int64]
    ranks: wp.array[int]
    times: wp.array[wp.vec2d]
    lengths: wp.array[float]
    background_lengths: wp.array[float]
    grid: Grid


@wp.func
def _scaled_direction(direction: wp.vec3d, scale: wp.float64):
    return wp.vec3d(direction[0] / scale, direction[1] / scale, direction[2] / scale)


@wp.func
def _difference_error(plane: wp.float64, origin: wp.float64, n: wp.float64):
    split = plane - n
    return (plane - (n + split)) + (split - origin)


@wp.func
def _may_round_planes(o: wp.vec3d, d: wp.vec3d, low: wp.vec3i, high: wp.vec3l):
    for a in range(3):
        if d[a] != wp.float64(0):
            # Include the largest aligned node that can straddle the clip box.
            left = wp.float64(low[a]) - wp.float64(4096)
            right = wp.float64(high[a]) + wp.float64(4096)
            edge = wp.where(wp.abs(left - o[a]) > wp.abs(right - o[a]), left, right)
            diff = edge - o[a]
            # If the furthest difference is exact and has ULP <= 1, every
            # integer plane between the bounds differs by an exact integer shift.
            if wp.abs(diff) > _UNIT_TIME_LIMIT or _difference_error(edge, o[a], diff) != wp.float64(0):
                return True
    return False


@wp.func
def _refine_plane_time(plane: wp.float64, origin: wp.float64, direction: wp.float64, t: wp.float64):
    # If subtraction was exact, IEEE division already rounded the plane time once.
    n = plane - origin
    n_lo = _difference_error(plane, origin, n)
    if n_lo == wp.float64(0) or t < wp.float64(0) or t > _UNIT_TIME_LIMIT:
        return t
    # TwoProduct (Dekker) gives the low part of t*direction. Correcting the
    # quotient from the residual avoids rounding the numerator and then the
    # quotient, which can merge adjacent representable times at an oblique edge.
    prod = t * direction
    prod_lo = product_error(t, direction, prod)
    residual = (n - prod) + (n_lo - prod_lo)
    return t + residual / direction


@wp.func
def _crossings(cross: wp.vec3d, boundary: wp.vec3l, o: wp.vec3d, d: wp.vec3d, t: wp.float64, end: wp.float64):
    first = wp.min(cross)
    tied = (first == cross[0] and (first == cross[1] or first == cross[2])) or (first == cross[1] and first == cross[2])
    # Recheck an old boundary after fixing a tie on the preceding DDA step.
    # The clipped end is another possible tie. Ordinary interior steps stay cheap.
    if tied or first <= t or first >= end:
        for a in range(3):
            if d[a] != wp.float64(0):
                cross[a] = _refine_plane_time(wp.float64(boundary[a]), o[a], d[a], cross[a])
    return cross


@wp.func
def _clip(o: wp.vec3d, d: wp.vec3d, low: wp.vec3i, high: wp.vec3l):
    start = wp.float64(0.0)
    end = _DOUBLE_MAX
    for axis in range(3):
        a = wp.float64(low[axis])
        b = wp.float64(high[axis])
        if d[axis] == wp.float64(0):
            if o[axis] < a or o[axis] >= b:
                return wp.vec2d(0.0)
        else:
            t0 = _refine_plane_time(a, o[axis], d[axis], (a - o[axis]) / d[axis])
            t1 = _refine_plane_time(b, o[axis], d[axis], (b - o[axis]) / d[axis])
            start = wp.max(start, wp.min(t0, t1))
            end = wp.min(end, wp.max(t0, t1))
    return wp.vec2d(start, end)


@wp.func
def _unresolved_suffix(end: wp.float64, o: wp.vec3d, d: wp.vec3d, low: wp.vec3i, high: wp.vec3l):
    if end != _UNIT_TIME_LIMIT:
        return end > _UNIT_TIME_LIMIT
    # An exit one voxel beyond 2**53 can round down to the limit. Multiplication
    # by this power of two is exact; test the outgoing face in coordinate space.
    q = o + _UNIT_TIME_LIMIT * d
    for a in range(3):
        if (d[a] > wp.float64(0) and q[a] >= wp.float64(high[a])) or (
            d[a] < wp.float64(0) and q[a] <= wp.float64(low[a])
        ):
            return False
    return True


@wp.func
def _forward_cell(q: wp.vec3d, d: wp.vec3d, low: wp.vec3i, high: wp.vec3l):
    p = wp.vec3i()
    for a in range(3):
        v = wp.floor(q[a])
        if d[a] < wp.float64(0) and v == q[a]:
            v -= wp.float64(1)
        p[a] = int(wp.clamp(v, wp.float64(low[a]), wp.float64(high[a]) - wp.float64(1)))
    return p


@wp.func
def _entry_cell(o: wp.vec3d, d: wp.vec3d, t: wp.float64, low: wp.vec3i, high: wp.vec3l):
    q = o + t * d
    p = _forward_cell(q, d, low, high)
    if t > wp.float64(0):
        for a in range(3):
            # A grazing entry position can round onto the next face even if
            # that face lies one representable time after the clip-box entry.
            if d[a] != wp.float64(0) and q[a] == wp.floor(q[a]):
                crossing = _refine_plane_time(q[a], o[a], d[a], (q[a] - o[a]) / d[a])
                before = crossing > t
                cell = q[a] - wp.float64(int(before == (d[a] > wp.float64(0))))
                p[a] = int(wp.clamp(cell, wp.float64(low[a]), wp.float64(high[a]) - wp.float64(1)))
    return p


@wp.func
def _cell_exit(p: wp.vec3i, dim: int, o: wp.vec3d, d: wp.vec3d, t: wp.float64, end: wp.float64, may_round: bool):
    cross = wp.vec3d(_DOUBLE_MAX)
    boundary = wp.vec3l()
    for a in range(3):
        if d[a] != wp.float64(0):
            base = wp.int64(p[a]) & -wp.int64(dim)
            boundary[a] = base + wp.int64(int(d[a] > wp.float64(0))) * wp.int64(dim)
            cross[a] = (wp.float64(boundary[a]) - o[a]) / d[a]
    if may_round:
        cross = _crossings(cross, boundary, o, d, t, end)
    leave = wp.min(end, wp.min(cross))
    return leave, cross, boundary


@wp.func
def _advance_cell(
    p: wp.vec3i,
    dim: int,
    o: wp.vec3d,
    d: wp.vec3d,
    leave: wp.float64,
    cross: wp.vec3d,
    boundary: wp.vec3l,
    low: wp.vec3i,
    high: wp.vec3l,
):
    next_p = _forward_cell(o + leave * d, d, low, high)
    for a in range(3):
        if cross[a] == leave:
            next_p[a] = int(boundary[a] - wp.int64(int(d[a] < wp.float64(0))))
        else:
            cell_base = p[a] & -dim
            cell = wp.clamp(next_p[a], cell_base, cell_base + (dim - 1))
            next_p[a] = wp.where(d[a] >= wp.float64(0), wp.max(cell, p[a]), wp.min(cell, p[a]))
    return next_p


def _make_trace(mode):
    count_only, fill, first = mode == "count", mode == "fill", mode == "first"

    @wp.kernel(enable_backward=False)
    def trace(
        grid: Grid,
        origins: wp.array[Any],
        directions: wp.array[Any],
        low: wp.vec3i,
        high: wp.vec3l,
        resident_low: wp.vec3i,
        resident_high: wp.vec3l,
        counts: wp.array[wp.int64],
        rows: RaySegments,
    ):
        i = wp.tid()
        status_slot = 0
        if wp.static(count_only):
            status_slot = origins.shape[0]
        if wp.static(first):
            rows.ranks[i] = -1
            rows.times[i] = wp.vec2d(-1.0)
        o, direction = wp.vec3d(origins[i]), wp.vec3d(directions[i])
        scale = wp.max(wp.abs(direction))
        if scale == wp.float64(0) or not wp.isfinite(direction) or not wp.isfinite(o):
            return
        # Traverse in dominant-axis voxel units. Squaring the original direction to
        # obtain its norm can overflow or underflow even for a one-voxel intersection.
        d = _scaled_direction(direction, scale)
        span = _clip(o, d, low, high)
        if span[1] < span[0]:
            return
        # At this distance distinct adjacent planes can share a binary64 time.
        # Reject the ambiguous traversal before a rounding tie can drop a voxel.
        if span[0] >= _UNIT_TIME_LIMIT or _unresolved_suffix(span[1], o, d, low, high):
            if wp.static(not fill):
                wp.atomic_max(counts, status_slot, wp.int64(1))
            return
        if span[1] == span[0]:
            return
        speed = wp.length(d)
        missing = wp.float64(0)
        if not (resident_low == low and resident_high == high):
            # The rest of the caller's box contributes to the exterior density.
            # This bounds even the flat leaf hash traversal by its allocated leaves.
            inside = wp.vec2d(0.0)
            if grid.active_count > 0 and resident_high[0] > wp.int64(resident_low[0]):
                inside = _clip(o, d, resident_low, resident_high)
            if inside[1] <= inside[0]:
                if wp.static(count_only):
                    rows.background_lengths[i] = float((span[1] - span[0]) * speed)
                return
            missing = ((inside[0] - span[0]) + (span[1] - inside[1])) * speed
            span = inside
        t = span[0]
        p = _entry_cell(o, d, t, resident_low, resident_high)
        count = wp.int64(0)
        may_round = _may_round_planes(o, d, resident_low, resident_high)
        while t < span[1]:
            loc = probe_extent(grid, p)
            dim = loc[1]
            leave, cross, boundary = _cell_exit(p, dim, o, d, t, span[1], may_round)
            if leave > t:
                rank = rank_from_address(grid, loc[0])
                length = (leave - t) * speed
                if rank >= 0:
                    entry = t / scale
                    exit_time = leave / scale
                    if wp.static(not fill):
                        if not wp.isfinite(exit_time) or exit_time <= entry:
                            wp.atomic_max(counts, status_slot, wp.int64(1))
                    if wp.static(first):
                        rows.ranks[i] = rank
                        rows.times[i] = wp.vec2d(entry, exit_time)
                        return
                    if wp.static(fill):
                        j = int(rows.offsets[i] + count)
                        rows.times[j] = wp.vec2d(entry, exit_time)
                        rows.lengths[j] = float(length)
                        rows.ranks[j] = rank
                    count += wp.int64(1)
                else:
                    missing += length
            if leave >= span[1]:
                break
            p = _advance_cell(p, dim, o, d, leave, cross, boundary, resident_low, resident_high)
            t = wp.max(leave, t)
        if wp.static(count_only):
            counts[i] = count
            rows.background_lengths[i] = float(missing)

    return trace


_count = _make_trace("count")
_fill = _make_trace("fill")
_first = _make_trace("first")


def _bound(value, name):
    try:
        coords = tuple(index(x) for x in value)
    except TypeError as exc:
        raise ValueError(f"{name} must contain three integer voxel coordinates") from exc
    limit = 2**31 if name == "upper" else 2**31 - 1
    if len(coords) != 3 or any(x < -(2**31) or x > limit for x in coords):
        raise ValueError(f"{name} is outside the signed 32-bit voxel domain")
    return wp.vec3l(*coords) if name == "upper" else wp.vec3i(*coords)


def _ray_box(origins, directions, lower, upper, device):
    for ray in (origins, directions):
        if (
            not isinstance(ray, wp.array)
            or ray.dtype not in (wp.vec3, wp.vec3d)
            or ray.ndim != 1
            or ray.device != device
        ):
            raise ValueError("origins and directions must be 1D vec3 or vec3d arrays on the grid device")
        _check_strides(ray.shape, ray.dtype, ray.strides)
    if origins.shape != directions.shape:
        raise ValueError("origins and directions must have the same shape")
    low, high = _bound(lower, "lower"), _bound(upper, "upper")
    if any(low[a] >= high[a] for a in range(3)):
        raise ValueError("each lower coordinate must be below its upper coordinate")
    return low, high


def _trace_domain(grid, origins, directions, lower, upper):
    device = grid.leaf_coords.device
    low, high = _ray_box(origins, directions, lower, upper, device)
    # Only cells inside the allocated leaf AABB can yield an active rank. A
    # zero-width box is a single uniform-background region even for masked grids.
    lower_clip = [max(int(low[a]), int(grid.directory.leaf_min[a]) * 8) for a in range(3)]
    upper_clip = [min(int(high[a]), (int(grid.directory.leaf_max[a]) + 1) * 8) for a in range(3)]
    resident_low = wp.vec3i(*lower_clip)
    if not grid.active_count or any(a >= b for a, b in zip(lower_clip, upper_clip, strict=True)):
        upper_clip = lower_clip
    resident_high = wp.vec3l(*upper_clip)
    return low, high, resident_low, resident_high


def trace_rays(grid: Grid, origins: wp.array, directions: wp.array, lower, upper) -> RaySegments:
    """Intersect forward rays with active unit voxels inside the half-open box [lower, upper).

    Inputs are equal-length 1D vec3 or vec3d arrays on the grid device. Direction magnitude need not be one.
    The exclusive upper boundary may be 2**31. Use vec3d for subvoxel resolution at large offsets.
    Segment lengths are in voxel units. A zero or nonfinite ray yields an empty row. Missed space
    inside the box contributes to the background length. The discrete ray paths are fixed during AD.
    Rays whose float64 parameters cannot resolve voxel crossings raise ValueError. Recenter a far
    origin to resolve traversal or rescale the direction if the returned time overflows.
    Traversal normalizes the dominant direction component to unit magnitude. Axis crossings that
    round to the same binary64 time in those units are simultaneous, so a grazing interval can
    have no separate segment.
    """
    device = grid.leaf_coords.device
    domain = _trace_domain(grid, origins, directions, lower, upper)
    n = len(origins)
    rows = RaySegments()
    rows.grid = grid
    # The last scan entry carries the precision flag alongside the required count
    # readback. The public row offsets have the usual n + 1 elements.
    counts = wp.zeros(n + 2, wp.int64, device=device)
    scanned = wp.zeros_like(counts)
    rows.offsets = scanned[: n + 1]
    rows.background_lengths = wp.zeros(n, float, device=device)
    trace_args = [grid, origins, directions, *domain, counts, rows]
    total = 0
    if n:
        wp.launch(_count, n, trace_args, device=device, record_tape=False)
        array_scan(counts, scanned, inclusive=False)
        total, status = scanned[n:].numpy()
        if status != total:
            raise ValueError(_RAY_PRECISION_ERROR)
        total = int(total)
    if total > 2**31 - 1:
        raise ValueError("ray segments exceed the Warp array dimension limit; split the ray batch")
    rows.ranks = wp.empty(total, int, device=device)
    rows.lengths = wp.empty(total, float, device=device)
    rows.times = wp.empty(total, wp.vec2d, device=device)
    if total:
        wp.launch(_fill, n, trace_args, device=device, record_tape=False)
    return rows


def first_active(grid: Grid, origins: wp.array, directions: wp.array, lower, upper) -> tuple[wp.array, wp.array]:
    """Return the first active rank and its (entry, exit) parameters for each forward ray.

    The result consists of an int32 array and a vec2d array, with one entry per
    ray. Misses have rank -1 and interval (-1, -1). Bounds and numerical
    conventions follow :func:`trace_rays`, including the precision check on
    the clipped box. Traversal stops at the first positive-length occupied
    interval. Times parameterize origin + time * direction.
    """
    device = grid.leaf_coords.device
    domain = _trace_domain(grid, origins, directions, lower, upper)
    n = len(origins)
    rows = RaySegments()
    rows.ranks = wp.empty(n, int, device=device)
    rows.times = wp.empty(n, wp.vec2d, device=device)
    if n:
        status = wp.zeros(1, wp.int64, device=device)
        wp.launch(_first, n, [grid, origins, directions, *domain, status, rows], device=device, record_tape=False)
        if status.numpy()[0]:
            raise ValueError(_RAY_PRECISION_ERROR)
    return rows.ranks, rows.times


@wp.func
def first_hit_time(rows: RaySegments, ray: int):
    """Return the entry time of the first active voxel, or -1 for a miss."""
    i = rows.offsets[ray]
    if i < rows.offsets[ray + 1]:
        return rows.times[int(i)][0]
    return wp.float64(-1)


@wp.func
def active_length(rows: RaySegments, ray: int):
    """Return total occupied length, including disconnected intervals."""
    length = float(0)
    for j in range(int(rows.offsets[ray]), int(rows.offsets[ray + 1])):
        length += rows.lengths[j]
    return length


@wp.func
def optical_depth(rows: RaySegments, ray: int, view: IndexMap, density: wp.array[float]):
    """Integrate an indexed scalar density, including the shared background, along a fixed ray."""
    depth = density[row_from_rank(view, -1)] * rows.background_lengths[ray]
    for j in range(int(rows.offsets[ray]), int(rows.offsets[ray + 1])):
        depth += density[row_from_rank(view, rows.ranks[j])] * rows.lengths[j]
    return depth


@wp.kernel
def _project(rows: RaySegments, view: IndexMap, density: wp.array[float], output: wp.array[float]):
    i = wp.tid()
    output[i] = wp.exp(-optical_depth(rows, i, view, density))


def transmission(rows: RaySegments, view: IndexMap, density: wp.array) -> wp.array:
    """Evaluate Beer-Lambert transmission on precomputed paths.

    Density is per voxel unit. The map must use the same topology and active ranks traced by
    trace_rays. Gradients flow to density and any differentiable segment lengths. Use
    replay_ray_geometry to propagate length gradients to the ray origins and directions.
    """
    device = rows.offsets.device
    if density.device != device or density.ndim != 1 or density.dtype != wp.float32:
        raise ValueError("density must be a 1D float32 array on the ray device")
    _check_strides(density.shape, density.dtype, density.strides)
    if len(density) < view.feature_count:
        raise ValueError("density is too short for the index map")
    a, b = rows.grid, view.grid
    if (
        b.leaf_coords.device != device
        or a.directory.buckets.ptr != b.directory.buckets.ptr
        or a.masks.ptr != b.masks.ptr
    ):
        raise ValueError("the ray paths and the index map must share a grid")
    grad = density.requires_grad or rows.lengths.requires_grad or rows.background_lengths.requires_grad
    output = wp.empty(len(rows.background_lengths), float, device=device, requires_grad=grad)
    if len(output):
        wp.launch(_project, len(output), inputs=[rows, view, density], outputs=[output], device=device)
    return output


@wp.kernel(enable_backward=False)
def _interval_count(rows: RaySegments, counts: wp.array[wp.int64]):
    i = wp.tid()
    n = wp.int64(0)
    last_end = wp.float64(-1)
    for j in range(int(rows.offsets[i]), int(rows.offsets[i + 1])):
        interval = rows.times[j]
        if interval[0] != last_end:
            n += wp.int64(1)
        last_end = interval[1]
    counts[i] = n


@wp.kernel(enable_backward=False)
def _interval_fill(rows: RaySegments, offsets: wp.array[wp.int64], intervals: wp.array[wp.vec2d]):
    i = wp.tid()
    dest = int(offsets[i])
    begin = wp.float64(-1)
    end = wp.float64(-1)
    for j in range(int(rows.offsets[i]), int(rows.offsets[i + 1])):
        interval = rows.times[j]
        if interval[0] != end:
            if begin >= wp.float64(0):
                intervals[dest] = wp.vec2d(begin, end)
                dest += 1
            begin = interval[0]
        end = interval[1]
    if begin >= wp.float64(0):
        intervals[dest] = wp.vec2d(begin, end)


def occupied_intervals(rows: RaySegments) -> tuple[wp.array, wp.array]:
    """Merge contiguous active voxels into disjoint [entry, exit) ray parameters in CSR order."""
    n = len(rows.background_lengths)
    device = rows.offsets.device
    counts = wp.zeros(n + 1, wp.int64, device=device)
    offsets, size = counts, 0
    if n:
        wp.launch(_interval_count, n, [rows, counts], device=device, record_tape=False)
        offsets, size = _scan_total(counts)
    intervals = wp.empty(size, wp.vec2d, device=device)
    if size:
        wp.launch(_interval_fill, n, [rows, offsets, intervals], device=device, record_tape=False)
    return offsets, intervals
