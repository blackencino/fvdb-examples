# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Extract shared marching-cubes vertices from resident sparse scalar grids."""

import math
from functools import cache

import warp as wp
from warp.geometry import IsoSurfaceMarchingCubes

from ._array import _scan_total
from .field import IndexMap
from .grid import Grid, _corner_address, rank_from_address, slot_coord
from .topology import active_addresses

_CORNERS = IsoSurfaceMarchingCubes.CUBE_CORNER_OFFSETS


@cache
def _case_tables(device):
    # The class publishes these constants for use by custom extractors.
    owners = []
    for lo, hi in IsoSurfaceMarchingCubes.EDGE_TO_CORNERS:
        a, b = _CORNERS[lo], _CORNERS[hi]
        owners.append((*map(min, a, b), next(i for i in range(3) if a[i] != b[i])))
    return (
        wp.array(IsoSurfaceMarchingCubes.CASE_TO_TRI_RANGE, dtype=int, device=device),
        wp.array(IsoSurfaceMarchingCubes.TRI_LOCAL_INDICES, dtype=int, device=device),
        wp.array(owners, dtype=int, device=device),
    )


@wp.kernel
def _gather_rows(rows: wp.array[int], features: wp.array[float], samples: wp.array[float]):
    rank = wp.tid()
    samples[rank] = features[rows[rank]]


@wp.func
def _slot(slots: wp.array[int], rank: int):
    if slots.shape[0] == 0:
        return rank
    return slots[rank]


@wp.func
def _neighbor(grid: Grid, p: wp.vec3i, slot: int, d: wp.vec3i):
    address = _corner_address(grid, p, slot, d)
    if grid.masks.shape[0] == 0:
        return address
    return rank_from_address(grid, address)


@wp.func
def _vertex_id(offsets: wp.array[wp.int64], case_and_edges: wp.array[int], i: int, axis: int):
    base = int(offsets[i] & wp.int64(0xFFFFFFFF))
    return base + wp.bit_count(case_and_edges[i] & ((1 << axis) - 1))


@wp.func
def _incident_cube_exists(grid: Grid, p: wp.vec3i, slot: int, axis: int):
    # The owner's own cube is incomplete. Try the other three cubes incident to the edge.
    for quadrant in range(1, 4):
        offset = wp.vec3i(0)
        offset[(axis + 1) % 3] = -(quadrant & 1)
        offset[(axis + 2) % 3] = -(quadrant >> 1)
        full = bool(True)
        for corner in range(8):
            d = offset + wp.vec3i(corner >> 2, (corner >> 1) & 1, corner & 1)
            if _neighbor(grid, p, slot, d) < 0:
                full = False
                break
        if full:
            return True
    return False


@wp.func
def _boundary_edges(grid: Grid, p: wp.vec3i, slot: int, i: int, values: wp.array[float], level: float):
    edges = int(0)
    for axis in range(3):
        d = wp.vec3i(0)
        d[axis] = 1
        endpoint = _neighbor(grid, p, slot, d)
        if endpoint >= 0:
            if (values[i] < level) != (values[endpoint] < level):
                if _incident_cube_exists(grid, p, slot, axis):
                    edges |= 1 << axis
    return edges


@wp.func
def _cell_case(grid: Grid, p: wp.vec3i, slot: int, values: wp.array[float], level: float):
    code = int(0)
    for j in range(wp.static(8)):
        d = wp.vec3i(
            wp.static(_CORNERS[j][0]),
            wp.static(_CORNERS[j][1]),
            wp.static(_CORNERS[j][2]),
        )
        a = _neighbor(grid, p, slot, d)
        if a < 0:
            return -1
        if values[a] < level:
            code |= 1 << j
    return code


@wp.kernel(enable_backward=False)
def _classify_cells(
    grid: Grid,
    slots: wp.array[int],
    values: wp.array[float],
    level: float,
    tri_ranges: wp.array[int],
    case_and_edges: wp.array[int],
    packed_counts: wp.array[wp.int64],
):
    i = wp.tid()
    slot = _slot(slots, i)
    p = slot_coord(grid.leaf_coords[slot >> 9], slot)
    code = _cell_case(grid, p, slot, values, level)
    if code < 0:
        # This cube emits no faces. A neighboring complete cube can still use its edges.
        edges = _boundary_edges(grid, p, slot, i, values, level)
        case_and_edges[i] = edges
        packed_counts[i] = wp.int64(wp.bit_count(edges))
        return
    # Global edge IDs are assigned by the lower endpoint on each axis.
    edges = ((code >> 1) & 1) | (((code >> 3) & 1) << 1) | (((code >> 4) & 1) << 2)
    if code & 1:
        edges ^= 7
    faces = (tri_ranges[code + 1] - tri_ranges[code]) // 3
    case_and_edges[i] = (code << 3) | edges
    packed_counts[i] = (wp.int64(faces) << wp.int64(32)) | wp.int64(wp.bit_count(edges))


@wp.kernel
def _emit_mesh(
    grid: Grid,
    slots: wp.array[int],
    values: wp.array[float],
    level: float,
    snap_tolerance: wp.float64,
    tri_ranges: wp.array[int],
    tri_edges: wp.array[int],
    edge_offsets: wp.array2d[int],
    case_and_edges: wp.array[int],
    offsets: wp.array[wp.int64],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    keys: wp.array[wp.vec2i],
):
    i = wp.tid()
    case_edges = case_and_edges[i]
    code = case_edges >> 3
    if case_edges == 0 or code == 255:
        return
    slot = _slot(slots, i)
    p = slot_coord(grid.leaf_coords[slot >> 9], slot)
    for axis in range(wp.static(3)):
        if case_edges & (1 << axis):
            d = wp.vec3i(0)
            d[axis] = 1
            a = _neighbor(grid, p, slot, d)
            # The endpoint signs differ. Float64 avoids overflow in the difference
            # between two finite float32 samples and preserves sensitivity to their scale.
            lo = wp.float64(values[i]) - wp.float64(level)
            hi = wp.float64(values[a]) - wp.float64(level)
            u = float(lo / (lo - hi))
            if snap_tolerance > wp.float64(0):
                if wp.abs(lo) < snap_tolerance:
                    u = 0.0
                elif wp.abs(hi) < snap_tolerance:
                    u = 1.0
                elif wp.abs(lo - hi) < wp.float64(1.0e18) and wp.abs(lo - hi) > wp.float64(1.0e-18):
                    # The reference extractor rounds each operation to float32.
                    # Outside this interval its division adjoint can over/underflow.
                    left = values[i] - level
                    right = values[a] - level
                    u = left / (left - right)
            idx = _vertex_id(offsets, case_and_edges, i, axis)
            vertices[idx] = wp.vec3(p) + wp.vec3(d) * u
            keys[idx] = wp.vec2i(i, a)
    start = tri_ranges[code]
    for f in range((tri_ranges[code + 1] - start) // 3):
        face = wp.vec3i(0)
        for v in range(wp.static(3)):
            e = tri_edges[start + 3 * f + v]
            d = wp.vec3i(edge_offsets[e, 0], edge_offsets[e, 1], edge_offsets[e, 2])
            owner = _neighbor(grid, p, slot, d)
            face[v] = _vertex_id(offsets, case_and_edges, owner, edge_offsets[e, 3])
        faces[int(offsets[i] >> wp.int64(32)) + f] = face


def _mesh_domain(grid, values):
    if not isinstance(values, wp.array) or values.dtype != wp.float32 or values.ndim != 1 or not values.is_contiguous:
        raise ValueError("values must be a contiguous one-dimensional float32 Warp array")
    view = grid if isinstance(grid, IndexMap.instance_type) else None
    if view is not None:
        grid = view.grid
    elif not isinstance(grid, Grid.instance_type):
        raise TypeError("grid must be a Grid or IndexMap")
    if values.device != grid.leaf_coords.device:
        raise ValueError("values and grid must reside on the same device")
    n = grid.active_count
    if view is None and len(values) != n:
        raise ValueError(
            "expected one scalar per active voxel in rank order. Dense leaf-slot arrays require fully sampled blocks."
        )
    if view is not None and len(values) < view.feature_count:
        raise ValueError("the feature array is too short for this index map")
    return grid, view


def _mesh_arrays(grid, view, values):
    n, device = grid.active_count, values.device
    slots = active_addresses(grid) if len(grid.masks) else wp.empty(0, int, device=device)
    if view is not None and len(view.active_rows):
        samples = wp.empty(n, float, device=device, requires_grad=values.requires_grad)
        wp.launch(_gather_rows, n, [view.active_rows, values], [samples], device=device)
        values = samples
    return slots, values


def marching_cubes(
    grid, values: wp.array[wp.float32], iso_value: float = 0.0, *, snap_tolerance: float = 0.0
) -> tuple[wp.array, wp.array, wp.array]:
    """Extract an indexed isosurface in voxel coordinates from fully sampled cubes.

    Args:
        grid: Grid or IndexMap. A cell emits triangles when all eight corners
            are active. This also applies to masks within a leaf.
        values: Float32 samples in compact active-rank order for a Grid. For an
            IndexMap, supply the external feature array, including the background
            row. An active corner may reference that row like any other.
        iso_value: Level of the extracted surface.
        snap_tolerance: Optional absolute field-value tolerance for snapping a
            crossing to its endpoint. Zero preserves invariance to field scaling.
            The study's fVDB-compatible scan reference used 1e-5 and
            float32 interpolation, selected here when snapping is enabled.

    Returns:
        Arrays of vertex positions (vec3f), triangles (vec3i), and pairs of source
        active ranks (vec2i) in ascending coordinate order along each crossing edge.
        Ranks identify distinct geometric endpoints even when feature rows alias.

    Warp Tape differentiates crossing positions when the field requires gradients.
    Connectivity is discrete. With a nonzero snap tolerance, snapped coordinates
    are constant on the selected branch.
    Counts are read back to allocate exactly sized outputs.
    """
    grid, view = _mesh_domain(grid, values)
    n = grid.active_count
    if not math.isfinite(snap_tolerance) or snap_tolerance < 0:
        raise ValueError("snap_tolerance must be finite and nonnegative")
    if not math.isfinite(iso_value):
        raise ValueError("iso_value must be finite")
    if n > (2**32 - 1) // 5:
        raise ValueError("input exceeds the supported packed marching-cubes count range")
    device = values.device
    nv, nf = 0, 0
    if n:
        slots, values = _mesh_arrays(grid, view, values)
        tri_ranges, tri_edges, edge_offsets = _case_tables(str(device))
        cases = wp.empty(n, int, device=device)
        counts = wp.zeros(n + 1, wp.int64, device=device)
        wp.launch(
            _classify_cells,
            dim=n,
            inputs=[grid, slots, values, iso_value, tri_ranges],
            outputs=[cases, counts],
            device=device,
            record_tape=False,
        )
        offsets, total = _scan_total(counts)
        nv, nf = total & 0xFFFFFFFF, (total >> 32) & 0xFFFFFFFF
        if max(nv, nf) > 2**31 - 1:
            raise ValueError("extracted mesh exceeds 32-bit vertex or triangle indexing")
    vertices = wp.empty(nv, wp.vec3, device=device, requires_grad=values.requires_grad)
    faces = wp.empty(nf, wp.vec3i, device=device)
    keys = wp.empty(nv, wp.vec2i, device=device)
    if nv:
        wp.launch(
            _emit_mesh,
            dim=n,
            inputs=[
                grid,
                slots,
                values,
                iso_value,
                snap_tolerance,
                tri_ranges,
                tri_edges,
                edge_offsets,
                cases,
                offsets,
            ],
            outputs=[vertices, faces, keys],
            device=device,
        )
    return vertices, faces, keys
