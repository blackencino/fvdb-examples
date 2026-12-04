# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Construct active topology from triangle overlap with closed voxel cells."""

import warp as wp

from ._array import _box_coord, _scan_total, _select_coords
from .grid import Grid, build_from_voxels


@wp.func
def _bounds(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    lo, hi = wp.min(a, wp.min(b, c)), wp.max(a, wp.max(b, c))
    for i in range(3):
        lo[i] = wp.ceil(lo[i] - wp.float64(0.5))
        hi[i] = wp.floor(hi[i] + wp.float64(0.5))
    return lo, hi


@wp.kernel(enable_backward=False)
def _box_counts(vertices: wp.array[wp.vec3], faces: wp.array[wp.vec3i], counts: wp.array[wp.int64]):
    i = wp.tid()
    face = faces[i]
    # Each count fits in int32 except this sentinel. The sum fits in int64.
    counts[i] = wp.int64(2147483648)
    if wp.min(face) < 0 or wp.max(face) >= vertices.shape[0]:
        return
    a, b, c = wp.vec3d(vertices[face[0]]), wp.vec3d(vertices[face[1]]), wp.vec3d(vertices[face[2]])
    if not wp.isfinite(a) or not wp.isfinite(b) or not wp.isfinite(c):
        return
    lo, hi = _bounds(a, b, c)
    if wp.min(lo) < wp.float64(-2147483648) or wp.max(hi) > wp.float64(2147483647):
        return
    dims = wp.vec3l(hi - lo) + wp.vec3l(1)
    cap = wp.int64(2147483646)
    if dims[0] <= cap // dims[1] and dims[0] * dims[1] <= cap // dims[2]:
        counts[i] = dims[0] * dims[1] * dims[2]


@wp.func
def _separates(axis: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    pa, pb, pc = wp.dot(axis, a), wp.dot(axis, b), wp.dot(axis, c)
    absolute = wp.abs(axis)
    radius = wp.float64(0.5) * (absolute[0] + absolute[1] + absolute[2])
    # Outward tolerance covers roundoff in the three dot products at contact.
    magnitude = wp.dot(absolute, wp.max(wp.abs(a), wp.max(wp.abs(b), wp.abs(c))))
    threshold = radius + wp.float64(8.0 * 2.220446049250313e-16) * wp.max(radius, magnitude)
    return wp.min(pa, wp.min(pb, pc)) > threshold or wp.max(pa, wp.max(pb, pc)) < -threshold


@wp.func
def _overlap(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    # The triangle AABB already tested the three box normals. The remaining
    # separating axes are the triangle normal and the nine pairs of edge axes.
    if _separates(wp.cross(b - a, c - a), a, b, c):
        return False
    for i in range(3):
        edge = wp.where(i == 0, b - a, wp.where(i == 1, c - b, a - c))
        for axis in range(3):
            basis = wp.vec3d()
            basis[axis] = wp.float64(1)
            if _separates(wp.cross(edge, basis), a, b, c):
                return False
    return True


@wp.kernel(enable_backward=False)
def _mark(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    offsets: wp.array[wp.int64],
    coords: wp.array[wp.vec3i],
    flags: wp.array[int],
):
    i = wp.tid()
    face_id = wp.lower_bound(offsets, wp.int64(i) + wp.int64(1)) - 1
    tri = faces[face_id]
    a, b, c = wp.vec3d(vertices[tri[0]]), wp.vec3d(vertices[tri[1]]), wp.vec3d(vertices[tri[2]])
    lo, hi = _bounds(a, b, c)
    dims = wp.vec3i(hi - lo) + wp.vec3i(1)
    j = i - int(offsets[face_id])
    p = _box_coord(wp.vec3i(lo), dims, j)
    center = wp.vec3d(p)
    if _overlap(a - center, b - center, c - center):
        coords[i] = p
        flags[i] = 1


def mesh_to_grid(vertices: wp.array, triangles: wp.array, *, layout: str = "tree") -> Grid:
    """Activate integer-centered unit cells that intersect a triangle, including boundary contact.

    Coordinates use voxel units. A sample at p denotes the closed box [p-0.5,p+0.5] on
    each axis. A triangle on a shared face marks both cells. Segments and points from
    degenerate triangles also count. The float64 separating-axis predicate rounds its
    projection bounds outward at contact. This returns discrete topology without gradients.
    Temporary storage scales with the sum of triangle-local voxel bounding box sizes.
    """
    if not isinstance(vertices, wp.array) or vertices.dtype != wp.vec3 or vertices.ndim != 1:
        raise ValueError("vertices must be a 1D vec3f Warp array")
    if not isinstance(triangles, wp.array) or triangles.dtype != wp.vec3i or triangles.ndim != 1:
        raise ValueError("triangles must be a 1D vec3i Warp array")
    if vertices.device != triangles.device or layout not in ("tree", "hash"):
        raise ValueError("mesh arrays must share a device and layout must be 'tree' or 'hash'")
    device = vertices.device
    if not len(triangles):
        return build_from_voxels(wp.empty(0, wp.vec3i, device=device), layout)
    if len(triangles) >= 2**31 - 1:
        raise ValueError("too many triangles for signed int32 array addressing")
    counts = wp.zeros(len(triangles) + 1, wp.int64, device=device)
    wp.launch(_box_counts, len(triangles), [vertices, triangles, counts], device=device, record_tape=False)
    offsets, n = _scan_total(counts)
    if n >= 2**31 - 1:
        raise ValueError("invalid triangle index, nonfinite or out-of-lattice vertex, or too many candidate cells")
    coords = wp.empty(n, wp.vec3i, device=device)
    flags = wp.zeros(n + 1, int, device=device)
    wp.launch(_mark, n, [vertices, triangles, offsets, coords, flags], device=device, record_tape=False)
    return build_from_voxels(_select_coords(coords, flags), layout)
