# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Differentiate the continuous geometry of a fixed set of ray-voxel intersections."""

from typing import Any

import warp as wp

from .grid import address_from_rank, slot_coord
from .rays import _DOUBLE_MAX, RaySegments, _ray_box, _refine_plane_time, _scaled_direction


@wp.func
def _faces(o: wp.vec3d, d: wp.vec3d, low: wp.vec3l, high: wp.vec3l):
    # Records (entry axis, entry plane, exit axis, exit plane). An entry
    # axis of -1 means the ray starts inside. An exit axis of -1 means a miss.
    faces = wp.vec4l(-1)
    if low[0] >= high[0] or low[1] >= high[1] or low[2] >= high[2]:
        return faces
    enter, leave = wp.float64(0), _DOUBLE_MAX
    for axis in range(wp.static(3)):
        a, b = low[axis], high[axis]
        delta = d[axis]
        if delta == wp.float64(0):
            if o[axis] < wp.float64(a) or o[axis] >= wp.float64(b):
                return wp.vec4l(-1)
        else:
            if delta < wp.float64(0):
                a, b = b, a
            near = _refine_plane_time(wp.float64(a), o[axis], delta, (wp.float64(a) - o[axis]) / delta)
            far = _refine_plane_time(wp.float64(b), o[axis], delta, (wp.float64(b) - o[axis]) / delta)
            if near > enter:
                enter = near
                faces[0] = wp.int64(axis)
                faces[1] = a
            if far < leave:
                leave = far
                faces[2] = wp.int64(axis)
                faces[3] = b
    if leave <= enter:
        return wp.vec4l(-1)
    return faces


@wp.kernel(enable_backward=False)
def _select_faces(
    rows: RaySegments,
    origins: wp.array[Any],
    directions: wp.array[Any],
    low: wp.vec3l,
    high: wp.vec3l,
    voxels: bool,
    faces: wp.array[wp.vec4l],
):
    i = wp.tid()
    ray = i
    lo, hi = low, high
    if voxels:
        ray = wp.lower_bound(rows.offsets, wp.int64(i) + wp.int64(1)) - 1
        slot = address_from_rank(rows.grid, rows.ranks[i])
        voxel = wp.vec3l(slot_coord(rows.grid.leaf_coords[slot >> 9], slot))
        lo, hi = wp.max(lo, voxel), wp.min(hi, voxel + wp.vec3l(1))
    o, v = wp.vec3d(origins[ray]), wp.vec3d(directions[ray])
    scale = wp.max(wp.abs(v))
    if scale == wp.float64(0) or not wp.isfinite(v) or not wp.isfinite(o):
        faces[i] = wp.vec4l(-1)
    else:
        faces[i] = _faces(o, _scaled_direction(v, scale), lo, hi)


@wp.func
def _endpoint(axis: wp.int64, plane: wp.int64, o: wp.vec3d, d: wp.vec3d):
    if axis < wp.int64(0):
        return wp.float64(0)
    i = int(axis)
    q = wp.float64(plane)
    return _refine_plane_time(q, o[i], d[i], (q - o[i]) / d[i])


@wp.func
def _interval(faces: wp.vec4l, o: wp.vec3d, d: wp.vec3d):
    return wp.vec2d(_endpoint(faces[0], faces[1], o, d), _endpoint(faces[2], faces[3], o, d))


@wp.kernel
def _segments(
    offsets: wp.array[wp.int64],
    origins: wp.array[Any],
    directions: wp.array[Any],
    faces: wp.array[wp.vec4l],
    spans: wp.array[wp.vec2d],
    times: wp.array[wp.vec2d],
    lengths: wp.array[float],
):
    i = wp.tid()
    if faces[i][2] < wp.int64(0):
        spans[i] = wp.vec2d()
        times[i] = wp.vec2d()
        lengths[i] = 0.0
        return
    ray = wp.lower_bound(offsets, wp.int64(i) + wp.int64(1)) - 1
    direction = wp.vec3d(directions[ray])
    scale = wp.max(wp.abs(direction))
    d = _scaled_direction(direction, scale)
    span = _interval(faces[i], wp.vec3d(origins[ray]), d)
    spans[i] = span
    times[i] = wp.vec2d(span[0] / scale, span[1] / scale)
    lengths[i] = float((span[1] - span[0]) * wp.length(d))


@wp.kernel
def _background(
    offsets: wp.array[wp.int64],
    origins: wp.array[Any],
    directions: wp.array[Any],
    faces: wp.array[wp.vec4l],
    spans: wp.array[wp.vec2d],
    lengths: wp.array[float],
):
    i = wp.tid()
    if faces[i][2] < wp.int64(0):
        lengths[i] = 0.0
        return
    direction = wp.vec3d(directions[i])
    d = _scaled_direction(direction, wp.max(wp.abs(direction)))
    box = _interval(faces[i], wp.vec3d(origins[i]), d)
    first, end = int(offsets[i]), int(offsets[i + 1])
    speed = wp.length(d)
    missing = (box[1] - box[0]) * speed
    if first < end:
        # Summing the actual gaps preserves a small background interval in
        # a nearly filled box. Each endpoint is read independently in reverse.
        missing = (
            wp.max(wp.float64(0), spans[first][0] - box[0]) + wp.max(wp.float64(0), box[1] - spans[end - 1][1])
        ) * speed
        for j in range(first + 1, end):
            missing += wp.max(wp.float64(0), spans[j][0] - spans[j - 1][1]) * speed
    lengths[i] = float(missing)


def replay_ray_geometry(rows: RaySegments, origins: wp.array, directions: wp.array, lower, upper) -> RaySegments:
    """Recompute differentiable times and lengths on a fixed active-voxel path.

    Pass the clipping bounds used by :func:`trace_rays`. The result shares its
    grid, active ranks and CSR offsets with `rows`. Use it inside a Tape to
    differentiate Beer-Lambert transmission or losses on segment geometry into
    origins and directions. Positive rescaling of a direction rescales the
    ray parameters inversely and preserves physical lengths in voxel units.

    The caller supplies rays with the same active-voxel sequence and resolvable
    times as the original trace. Retrace after changing voxel membership or order.
    At tied clipping planes the lowest axis wins. At a zero-time entry the ray
    origin wins. These choices specify one branch at a kink. Tangent intervals,
    misses, and zero or nonfinite rays produce zero geometry.
    """
    device = rows.offsets.device
    low, high = _ray_box(origins, directions, lower, upper, device)
    n, count = len(origins), len(rows.ranks)
    if len(rows.offsets) != n + 1:
        raise ValueError("expected one origin and direction per traced ray")
    out = RaySegments()
    out.grid, out.offsets, out.ranks = rows.grid, rows.offsets, rows.ranks
    grad = origins.requires_grad or directions.requires_grad
    out.times = wp.empty(count, wp.vec2d, device=device, requires_grad=grad)
    out.lengths = wp.empty(count, float, device=device, requires_grad=grad)
    out.background_lengths = wp.empty(n, float, device=device, requires_grad=grad)
    spans = wp.empty(count, wp.vec2d, device=device, requires_grad=grad)
    args = [rows, origins, directions, wp.vec3l(low), high]
    if count:
        voxel_faces = wp.empty(count, wp.vec4l, device=device)
        wp.launch(_select_faces, count, [*args, True], [voxel_faces], device=device, record_tape=False)
        wp.launch(
            _segments,
            count,
            [rows.offsets, origins, directions, voxel_faces],
            [spans, out.times, out.lengths],
            device=device,
        )
    if n:
        box_faces = wp.empty(n, wp.vec4l, device=device)
        wp.launch(_select_faces, n, [*args, False], [box_faces], device=device, record_tape=False)
        wp.launch(
            _background,
            n,
            [rows.offsets, origins, directions, box_faces, spans],
            [out.background_lengths],
            device=device,
        )
    return out
