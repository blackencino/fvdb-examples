# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Uniform dual contouring of a resident scalar field."""

import math

import warp as wp

from ._array import _scan_total
from .grid import Grid, slot_coord
from .meshing import _cell_case, _mesh_arrays, _mesh_domain, _neighbor, _slot

_Ranks = wp.types.vector(8, wp.int32)
# Local corner numbers use z-fast XYZ order. Each edge starts at its low endpoint.
_FAN_AXES = ((2, 1), (2, 0), (1, 0))
_EDGES = tuple((i, axis) for axis in range(3) for i in range(8) if i & (4 >> axis) == 0)


@wp.func
def _offset(i: int):
    return wp.vec3i(i >> 2, (i >> 1) & 1, i & 1)


@wp.kernel(enable_backward=False)
def _classify(grid: Grid, slots: wp.array[int], values: wp.array[float], level: float, cells: wp.array[wp.int64]):
    i = wp.tid()
    if not wp.isfinite(values[i]):
        # The high word counts nonfinite samples in the same scan as surface cells.
        cells[i] = wp.int64(1) << wp.int64(32)
        return
    slot = _slot(slots, i)
    p = slot_coord(grid.leaf_coords[slot >> 9], slot)
    case = _cell_case(grid, p, slot, values, level)
    cells[i] = wp.int64(case > 0 and case < 255)


@wp.kernel
def _gradients(
    grid: Grid,
    slots: wp.array[int],
    values: wp.array[float],
    gradients: wp.array[wp.vec3d],
):
    i = wp.tid()
    slot = _slot(slots, i)
    p = slot_coord(grid.leaf_coords[slot >> 9], slot)
    g = wp.vec3d()
    for axis in range(wp.static(3)):
        d = wp.vec3i()
        d[axis] = 1
        lo = _neighbor(grid, p, slot, -d)
        hi = _neighbor(grid, p, slot, d)
        low = wp.float64(values[wp.where(lo >= 0, lo, i)])
        high = wp.float64(values[wp.where(hi >= 0, hi, i)])
        g[axis] = (high - low) * wp.float64(0.5)
    gradients[i] = g


@wp.kernel
def _place_vertices(
    grid: Grid,
    slots: wp.array[int],
    values: wp.array[float],
    gradients: wp.array[wp.vec3d],
    surface: wp.array[int],
    remap: wp.array[int],
    level: float,
    positions: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
):
    cell = wp.tid()
    vertex = remap[cell]
    if remap[cell + 1] == vertex:
        return
    i = surface[cell]
    slot = _slot(slots, i)
    p = slot_coord(grid.leaf_coords[slot >> 9], slot)
    ranks = _Ranks()
    for j in range(wp.static(8)):
        ranks[j] = _neighbor(grid, p, slot, _offset(j))
    matrix = wp.mat33d()
    rhs = wp.vec3d()
    center = wp.vec3d()
    count = int(0)
    for j in range(wp.static(12)):
        corner = wp.static(_EDGES[j][0])
        axis = wp.static(_EDGES[j][1])
        a = ranks[corner]
        b = ranks[wp.static(corner | (4 >> axis))]
        va = wp.float64(values[a]) - wp.float64(level)
        vb = wp.float64(values[b]) - wp.float64(level)
        if (va < wp.float64(0)) != (vb < wp.float64(0)):
            t = va / (va - vb)
            point = wp.vec3d(_offset(corner))
            point[axis] = t
            n = wp.normalize(wp.lerp(gradients[a], gradients[b], t))
            center = center + point
            matrix = matrix + wp.outer(n, n)
            rhs = rhs + n * wp.dot(n, point)
            count += 1
    # The centroid regularizer chooses the unconstrained directions in planar cells.
    center = center / wp.float64(count)
    regularized = matrix + wp.identity(n=3, dtype=wp.float64) * wp.float64(0.05)
    local = center + wp.inverse(regularized) * (rhs - matrix * center)
    local = wp.min(wp.max(local, wp.vec3d(0.0)), wp.vec3d(1.0))
    positions[vertex] = wp.vec3(wp.vec3d(p) + local)
    normals[vertex] = wp.vec3(wp.normalize(gradients[i]))


@wp.kernel(enable_backward=False)
def _gather_fans(
    grid: Grid,
    slots: wp.array[int],
    values: wp.array[float],
    cells: wp.array[wp.int64],
    level: float,
    surface: wp.array[int],
    fans: wp.array2d[wp.vec4i],
    counts: wp.array[wp.int64],
    used: wp.array[int],
):
    i = wp.tid()
    vertex = int(cells[i])
    if cells[i + 1] == cells[i]:
        return
    surface[vertex] = i
    slot = _slot(slots, i)
    p = slot_coord(grid.leaf_coords[slot >> 9], slot)
    count = int(0)
    for axis in range(wp.static(3)):
        d = wp.vec3i()
        d[axis] = 1
        endpoint = _neighbor(grid, p, slot, d)
        fan = wp.vec4i(-1)
        if (values[i] < level) != (values[endpoint] < level):
            # Cyclically order the four cells around the edge. The 0-2 diagonal
            # joins the edge owner's cell to the opposite one for all three axes.
            u, v = wp.vec3i(), wp.vec3i()
            u[wp.static(_FAN_AXES[axis][0])] = -1
            v[wp.static(_FAN_AXES[axis][1])] = -1
            a = _neighbor(grid, p, slot, u)
            b = _neighbor(grid, p, slot, u + v)
            c = _neighbor(grid, p, slot, v)
            if a >= 0 and b >= 0 and c >= 0:
                if cells[a] != cells[a + 1] and cells[b] != cells[b + 1] and cells[c] != cells[c + 1]:
                    fan = wp.vec4i(vertex, int(cells[a]), int(cells[b]), int(cells[c]))
                    for j in range(wp.static(4)):
                        wp.atomic_max(used, fan[j], 1)
                    count += 1
        fans[vertex, axis] = fan
    counts[vertex] = wp.int64(count)


@wp.kernel(enable_backward=False)
def _triangulate(
    fans: wp.array2d[wp.vec4i],
    offsets: wp.array[wp.int64],
    surface: wp.array[int],
    remap: wp.array[int],
    gradients: wp.array[wp.vec3d],
    positions: wp.array[wp.vec3],
    triangles: wp.array[wp.vec3i],
):
    vertex = wp.tid()
    first = int(offsets[vertex]) * 2
    for axis in range(wp.static(3)):
        fan = fans[vertex, axis]
        if fan[0] >= 0:
            for j in range(wp.static(2)):
                a, b, c = fan[0], fan[j + 1], fan[j + 2]
                reference = gradients[surface[a]] + gradients[surface[b]] + gradients[surface[c]]
                a, b, c = int(remap[a]), int(remap[b]), int(remap[c])
                normal = wp.cross(
                    wp.vec3d(positions[b]) - wp.vec3d(positions[a]), wp.vec3d(positions[c]) - wp.vec3d(positions[a])
                )
                if wp.dot(normal, reference) < wp.float64(0):
                    b, c = c, b
                triangles[first + j] = wp.vec3i(a, b, c)
            first += 2


def dual_contour(grid, values: wp.array[wp.float32], iso_value: float = 0.0) -> tuple[wp.array, wp.array, wp.array]:
    """Extract a uniform dual surface with one vertex per participating grid cell.

    Supply a Grid and compact active-rank values, or an IndexMap and its external
    float32 feature array. Coordinates and normals are in voxel space. A corner
    equal to the level is outside. Missing face neighbors use the center value
    in the Hermite central-difference stencil. Four complete incident cells
    form two triangles around each crossing grid edge. Only referenced
    vertices are returned.

    Vertex placement minimizes the squared tangent-plane errors plus 0.05
    times the squared distance to the crossing centroid, then clamps each
    coordinate to the cell. Returns vec3f positions, vec3i triangles, and
    normalized anchor gradients (vec3f; zero for a zero gradient). Edge
    fractions and nonzero gradient directions are invariant to positive field
    scaling. Tape differentiates positions and
    normals on fixed crossing, connectivity and clamp branches.
    """
    grid, view = _mesh_domain(grid, values)
    if not math.isfinite(iso_value) or abs(iso_value) > 3.4028234663852886e38:
        raise ValueError("iso_value must be finite and representable as float32")
    n, device = grid.active_count, values.device
    nc, nv, nf = 0, 0, 0
    if n:
        slots, values = _mesh_arrays(grid, view, values)
        flags = wp.zeros(n + 1, wp.int64, device=device)
        wp.launch(_classify, n, [grid, slots, values, iso_value], [flags], device=device, record_tape=False)
        cells, nc = _scan_total(flags)
        if nc >> 32:
            raise ValueError("dual contouring requires finite active scalar samples")
    if nc:
        surface = wp.empty(nc, int, device=device)
        fans = wp.empty((nc, 3), wp.vec4i, device=device)
        counts = wp.zeros(nc + 1, wp.int64, device=device)
        used = wp.zeros(nc + 1, int, device=device)
        wp.launch(
            _gather_fans,
            n,
            [grid, slots, values, cells, iso_value],
            [surface, fans, counts, used],
            device=device,
            record_tape=False,
        )
        offsets, quads = _scan_total(counts)
        nf = 2 * quads
        if nf > 2**31 - 1:
            raise ValueError("dual mesh exceeds 32-bit triangle indexing")
        if nf:
            remap, nv = _scan_total(used)
    positions = wp.empty(nv, wp.vec3, device=device, requires_grad=values.requires_grad)
    normals = wp.empty_like(positions)
    faces = wp.empty(nf, wp.vec3i, device=device)
    if nf:
        gradients = wp.empty(n, wp.vec3d, device=device, requires_grad=values.requires_grad)
        wp.launch(_gradients, n, [grid, slots, values], [gradients], device=device)
        wp.launch(
            _place_vertices,
            nc,
            [grid, slots, values, gradients, surface, remap, iso_value],
            [positions, normals],
            device=device,
        )
        wp.launch(
            _triangulate,
            nc,
            [fans, offsets, surface, remap, gradients, positions],
            [faces],
            device=device,
            record_tape=False,
        )
    return positions, faces, normals
