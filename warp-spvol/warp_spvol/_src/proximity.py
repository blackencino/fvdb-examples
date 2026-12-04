# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Closest-face queries on resident triangle arrays."""

import math

import warp as wp

from ._triangles import (
    _closest_weights,
    _distance_difference,
    _distance_sq,
    _residual,
    _triangle_witness,
    closest_point_on_triangle,
)


@wp.kernel(enable_backward=False)
def _valid_indices(nv: int, faces: wp.array[wp.vec3i], invalid: wp.array[int]):
    f = faces[wp.tid()]
    if wp.min(f) < 0 or wp.max(f) >= nv:
        wp.atomic_or(invalid, 0, 1)


@wp.func
def _face_vertices(vertices: wp.array[wp.vec3], f: wp.vec3i):
    # Use a consistent order when scoring a triangle in either winding.
    lo, hi = wp.min(f[0], f[1]), wp.max(f[0], f[1])
    return (
        wp.vec3d(vertices[wp.min(lo, f[2])]),
        wp.vec3d(vertices[wp.max(lo, wp.min(hi, f[2]))]),
        wp.vec3d(vertices[wp.max(hi, f[2])]),
    )


@wp.func
def _face_point(q: wp.vec3d, vertices: wp.array[wp.vec3], face: wp.vec3i):
    a, b, c = _face_vertices(vertices, face)
    point, _weights = _triangle_witness(q, a, b, c)
    return point


@wp.func
def _wins_tie(q: wp.vec3d, vertices: wp.array[wp.vec3], faces: wp.array[wp.vec3i], candidate: int, current: int):
    # A large shared normal distance can make distinct squared distances round
    # to the same double. Compare the projections after canceling that term.
    if candidate < 0:
        return False
    if current < 0:
        return True
    a = _face_point(q, vertices, faces[candidate])
    b = _face_point(q, vertices, faces[current])
    delta = _distance_difference(q, a, b)
    return delta < wp.float64(0) or (delta == wp.float64(0) and candidate < current)


@wp.kernel(enable_backward=False)
def _closest_lanes(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    points: wp.array[wp.vec3],
    start: int,
    distances: wp.array2d[wp.float64],
    choices: wp.array2d[int],
):
    i, lane = wp.tid()
    p = wp.vec3d(points[start + i])
    best = wp.float64(math.inf)
    nearest = int(-1)
    for j in range(lane, faces.shape[0], distances.shape[1]):
        f = faces[j]
        a, b, c = _face_vertices(vertices, f)
        d = _distance_sq(p, a, b, c)
        if d < best or (d == best and _wins_tie(p, vertices, faces, j, nearest)):
            best = d
            nearest = j
    distances[i, lane] = best
    choices[i, lane] = nearest


@wp.kernel(enable_backward=False)
def _choose_face(
    vertices: wp.array[wp.vec3],
    triangles: wp.array[wp.vec3i],
    points: wp.array[wp.vec3],
    start: int,
    distances: wp.array2d[wp.float64],
    choices: wp.array2d[int],
    faces: wp.array[int],
):
    i = wp.tid()
    p = wp.vec3d(points[start + i])
    best = wp.float64(math.inf)
    nearest = int(-1)
    for lane in range(distances.shape[1]):
        d = distances[i, lane]
        f = choices[i, lane]
        if d < best or (d == best and _wins_tie(p, vertices, triangles, f, nearest)):
            best = d
            nearest = f
    faces[start + i] = nearest


@wp.kernel(enable_backward=False)
def _locate_points(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    points: wp.array[wp.vec3],
    choices: wp.array[int],
    weights: wp.array[wp.vec2d],
):
    i = wp.tid()
    nearest = choices[i]
    if nearest >= 0:
        f = faces[nearest]
        p, a, b, c = wp.vec3d(points[i]), wp.vec3d(vertices[f[0]]), wp.vec3d(vertices[f[1]]), wp.vec3d(vertices[f[2]])
        if _distance_sq(p, a, b, c) == wp.float64(0):
            # Reconstruction from barycentrics can round an exact contact off its plane.
            weights[i] = wp.vec2d(wp.float64(-1))
        else:
            weights[i] = _closest_weights(p, a, b, c)


@wp.kernel
def _witness_distances(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    points: wp.array[wp.vec3],
    choices: wp.array[int],
    weights: wp.array[wp.vec2d],
    distances: wp.array[float],
):
    i = wp.tid()
    nearest = choices[i]
    if nearest < 0:
        distances[i] = float(math.inf)
        return
    f = faces[nearest]
    p, a, b, c = wp.vec3d(points[i]), wp.vec3d(vertices[f[0]]), wp.vec3d(vertices[f[1]]), wp.vec3d(vertices[f[2]])
    if weights.shape[0]:
        if weights[i][0] < wp.float64(0):
            distances[i] = 0.0
            return
        d2 = wp.length_sq(_residual(p, a, b, c, weights[i]))
    else:
        d2 = _distance_sq(p, a, b, c)
    if d2 > wp.float64(0):
        distances[i] = float(wp.sqrt(d2))
    else:
        distances[i] = 0.0


def _closest_faces(vertices, triangles, points):
    device = vertices.device
    for array, dtype in ((vertices, wp.vec3), (triangles, wp.vec3i), (points, wp.vec3)):
        if array.ndim != 1 or array.dtype != dtype or array.device != device:
            raise ValueError("expected 1D vec3f vertices/points and vec3i triangles on one device")
    nq, nf = len(points), len(triangles)
    selected = wp.full(nq, -1, dtype=int, device=device)
    if nf and nq:
        invalid = wp.zeros(1, int, device=device)
        wp.launch(_valid_indices, nf, [len(vertices), triangles], [invalid], device=device, record_tape=False)
        if invalid.numpy()[0]:
            raise ValueError("triangle index outside vertex array")
        lanes = min(nf, 128)
        chunk = min(nq, 8192)
        scores = wp.empty((chunk, lanes), wp.float64, device=device)
        choices = wp.empty((chunk, lanes), int, device=device)
        for start in range(0, nq, chunk):
            length = min(chunk, nq - start)
            wp.launch(
                _closest_lanes,
                (length, lanes),
                [vertices, triangles, points, start],
                [scores, choices],
                device=device,
                record_tape=False,
            )
            wp.launch(
                _choose_face,
                length,
                [vertices, triangles, points, start, scores, choices],
                [selected],
                device=device,
                record_tape=False,
            )
    return selected


def mesh_point_distances(vertices: wp.array, triangles: wp.array, points: wp.array) -> tuple[wp.array, wp.array]:
    """Return (unsigned distances, closest face IDs) at a batch of points in mesh coordinates.

    This exact all-face query is intended for small batches of optimization probes.
    Its work scales with points times triangles and its scratch memory is bounded.
    Warp Tape differentiates the selected distance in both the points and vertices.
    Selection is discrete. Exact ties select the lowest face ID, and exact contact
    uses the zero subgradient. An empty mesh returns positive infinity and face -1.
    Supply finite vec3 coordinates and int32 triangle indices on the same device.
    """
    selected = _closest_faces(vertices, triangles, points)
    nq, nf, device = len(points), len(triangles), vertices.device
    values = wp.empty(nq, float, device=device, requires_grad=vertices.requires_grad or points.requires_grad)
    if nq:
        weights = wp.empty(nq if values.requires_grad and nf else 0, wp.vec2d, device=device)
        if len(weights):
            wp.launch(
                _locate_points, nq, [vertices, triangles, points, selected], [weights], device=device, record_tape=False
            )
        wp.launch(_witness_distances, nq, [vertices, triangles, points, selected, weights], [values], device=device)
    return values, selected


@wp.kernel
def _witness_points(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    points: wp.array[wp.vec3],
    selected: wp.array[int],
    closest: wp.array[wp.vec3],
    weights: wp.array[wp.vec3],
):
    i = wp.tid()
    face = selected[i]
    if face < 0:
        closest[i] = wp.vec3(float(math.nan))
        weights[i] = wp.vec3(0.0)
        return
    indices = faces[face]
    p, w = closest_point_on_triangle(points[i], vertices[indices[0]], vertices[indices[1]], vertices[indices[2]])
    closest[i] = p
    weights[i] = w


def mesh_closest_points(
    vertices: wp.array, triangles: wp.array, points: wp.array
) -> tuple[wp.array, wp.array, wp.array]:
    """Return (closest points, face IDs, barycentric weights) for finite vec3f query points.

    Supply vec3f vertices and vec3i triangle indices on the same device. The
    three weights follow the triangle's vertex order and can interpolate
    vertex features. Positions and weights round separately to float32.
    On very long edges, the returned point can resolve displacements lost
    in a reconstruction from rounded weights. Face selection uses the all-face search of
    mesh_point_distances, including its lowest-ID tie rule. An empty mesh
    yields NaN positions, face -1, and zero weights. Warp Tape differentiates
    both positions and weights within a fixed closest-feature region.
    """
    selected = _closest_faces(vertices, triangles, points)
    device = vertices.device
    closest = wp.empty(
        len(points), wp.vec3, device=device, requires_grad=vertices.requires_grad or points.requires_grad
    )
    weights = wp.empty_like(closest)
    if len(points):
        wp.launch(
            _witness_points, len(points), [vertices, triangles, points, selected], [closest, weights], device=device
        )
    return closest, selected, weights
