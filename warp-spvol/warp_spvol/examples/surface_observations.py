# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Supervise a sparse scalar field with unorganized 3D observations of its zero surface."""

import warp as wp

import warp_spvol as sv


@wp.kernel(enable_backward=False)
def _centroids(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.vec3i], bin_scale: wp.float64, centers: wp.array[wp.vec3d]
):
    i = wp.tid()
    f = faces[i]
    a, b, c = wp.vec3d(vertices[f[0]]), wp.vec3d(vertices[f[1]]), wp.vec3d(vertices[f[2]])
    centers[i] = (a + ((b - a) + (c - a)) / wp.float64(3.0)) * bin_scale


@wp.func
def _residual(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, w: wp.vec3):
    anchor = wp.vec3d(a)
    return wp.vec3d(p) - anchor - wp.float64(w[1]) * (wp.vec3d(b) - anchor) - wp.float64(w[2]) * (wp.vec3d(c) - anchor)


@wp.kernel(enable_backward=False)
def _correspondences(
    grid: sv.Grid,
    offsets: wp.array[int],
    ids: wp.array[int],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    points: wp.array[wp.vec3],
    bin_scale: wp.float64,
    selected: wp.array[int],
    weights: wp.array[wp.vec3],
):
    i = wp.tid()
    p = points[i]
    center = wp.vec3d()
    for axis in range(wp.static(3)):
        center[axis] = wp.floor(wp.float64(p[axis]) * bin_scale + wp.float64(0.5))

    best = wp.float64(1.0)
    face = int(-1)
    barycentric = wp.vec3(0.0)
    # Each face spans at most one bin along each axis, and a bin is at
    # least one voxel wide. Any face within a voxel has its centroid here.
    for k in range(125):
        cell = center + wp.vec3d(wp.vec3i(k // 25 - 2, k // 5 % 5 - 2, k % 5 - 2))
        if wp.min(cell) >= wp.float64(-2147483648.0) and wp.max(cell) <= wp.float64(2147483647.0):
            run = sv.point_range(grid, offsets, wp.vec3i(cell))
            for j in range(run[0], run[1]):
                candidate = ids[j]
                f = faces[candidate]
                a, b, c = vertices[f[0]], vertices[f[1]], vertices[f[2]]
                _, w = sv.closest_point_on_triangle(p, a, b, c)
                distance = wp.length_sq(_residual(p, a, b, c, w))
                if distance < best or (distance == best and candidate < face):
                    best = distance
                    face = candidate
                    barycentric = w
    selected[i] = face
    weights[i] = barycentric


@wp.kernel
def _distances(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    points: wp.array[wp.vec3],
    selected: wp.array[int],
    weights: wp.array[wp.vec3],
    squared: wp.array[wp.float64],
):
    i = wp.tid()
    face = selected[i]
    squared[i] = wp.float64(1.0)
    if face >= 0:
        f = faces[face]
        residual = _residual(points[i], vertices[f[0]], vertices[f[1]], vertices[f[2]], weights[i])
        squared[i] = wp.length_sq(residual)


def surface_observation_loss(grid, values, points):
    """Return per-point squared distances to the marching-cubes surface, capped at one voxel squared.

    Observations are finite vec3f positions in the grid's voxel frame. Each call
    re-extracts the zero set and reassigns the closest triangle. The support can
    change between evaluations. At a locally unique closest point the residual is
    orthogonal to motion of the witness along its triangle, edge or vertex. Holding
    its barycentric coordinates fixed gives the first derivative of squared distance.
    Warp differentiates the residual and marching-cubes vertex positions. A point
    farther than one voxel from the mesh contributes a constant loss.
    """
    if not isinstance(points, wp.array) or points.ndim != 1 or points.dtype != wp.vec3:
        raise ValueError("points must be a one-dimensional vec3f array")
    if points.device != values.device:
        raise ValueError("points and scalar values must be on the same device")
    device = points.device
    squared = wp.empty(
        len(points), wp.float64, device=device, requires_grad=values.requires_grad or points.requires_grad
    )
    if not len(points):
        return squared
    vertices, faces, _ = sv.marching_cubes(grid, values)
    topology = grid.grid if isinstance(grid, sv.IndexMap.instance_type) else grid
    bounds = topology.directory
    # At a large lattice offset a float32 mesh vertex can round outside its
    # source cell. Use a bin at least as wide as the largest float32 spacing.
    minimum = 8 * min(bounds.leaf_min)
    maximum = 8 * max(bounds.leaf_max) + 7
    extent = max(abs(minimum), abs(maximum))
    bin_scale = 1.0 / (1 << max(0, extent.bit_length() - 24))
    centers = wp.empty(len(faces), wp.vec3d, device=device)
    if len(faces):
        wp.launch(_centroids, len(faces), [vertices, faces, bin_scale], [centers], device=device, record_tape=False)
    directory, offsets, ids = sv.bin_points(centers, layout="hash")
    selected = wp.empty(len(points), int, device=device)
    weights = wp.empty(len(points), wp.vec3, device=device)
    wp.launch(
        _correspondences,
        len(points),
        [directory, offsets, ids, vertices, faces, points, bin_scale],
        [selected, weights],
        device=device,
        record_tape=False,
    )
    wp.launch(_distances, len(points), [vertices, faces, points, selected, weights], [squared], device=device)
    return squared
