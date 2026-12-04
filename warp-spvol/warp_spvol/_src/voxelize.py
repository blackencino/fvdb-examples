# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Build truncated distance fields from triangles in unit, axis-aligned voxel coordinates."""

import math
import operator

import numpy as np
import warp as wp
from warp.utils import array_scan, radix_sort_pairs

from ._array import _box_coord, _box_offset, _scan_total
from ._triangles import (
    _closest_weights,
    _distance_sq,
    _residual,
    limits,
    raster_distance_sq,
    strip_frame,
    transverse_bounds,
    unrotate,
    wide_projection,
)
from .field import ValueField, _cell_origin, _Corners, _in_lattice, _trilinear, value_field
from .grid import LeafDirectory, _blocks_from_directory, _build_directory, _local, _shr, find_leaf, slot_coord
from .proximity import mesh_point_distances  # noqa: F401 - retain the original import path.

_PAGE_BITS = wp.constant(18)
_PAGE_SIZE = 1 << 18


@wp.struct
class DistanceIndexGrid:
    """Sparse triangle distances in an external, paged float32 array.

    Each active site owns a 64-bit row index. Row zero stores the positive
    truncated distance used for all missing sites. Rows are ordered by leaf and
    then by local voxel index (z fastest). The directory is the same one used by
    the scalar and index fields.
    """

    directory: LeafDirectory
    leaf_coords: wp.array[wp.vec3i]
    masks: wp.array[wp.uint32]
    word_offsets: wp.array[wp.uint16]
    leaf_offsets: wp.array[wp.int64]
    values: wp.array2d[wp.float32]
    active_count: wp.int64


@wp.func
def _row(field: DistanceIndexGrid, leaf: int, slot: int):
    if leaf >= 0:
        word = leaf * 16 + (slot >> 5)
        bit = wp.uint32(1) << wp.uint32(slot & 31)
        mask = field.masks[word]
        if (mask & bit) != wp.uint32(0):
            before = int(field.word_offsets[word]) + wp.bit_count(mask & (bit - wp.uint32(1)))
            return field.leaf_offsets[leaf] + wp.int64(before + 1)
    return wp.int64(0)


@wp.func
def distance_index(field: DistanceIndexGrid, p: wp.vec3i):
    """Return the compact feature row for an integer voxel; missing voxels use row zero."""
    return _row(field, find_leaf(field.directory, p), _local(p, 3))


@wp.func
def _read_row(field: DistanceIndexGrid, row: wp.int64):
    return field.values[int(row >> wp.int64(_PAGE_BITS)), int(row & wp.int64(262143))]


@wp.func
def read_distance(field: DistanceIndexGrid, p: wp.vec3i):
    """Read unsigned distance at an integer voxel, in voxel units."""
    return _read_row(field, distance_index(field, p))


@wp.func
def sample_distance(field: DistanceIndexGrid, p: wp.vec3):
    """Trilinearly interpolate the field at a position in voxel coordinates."""
    if not _in_lattice(p):
        return _read_row(field, wp.int64(0))
    base = _cell_origin(p)
    frac = p - wp.vec3(base)
    corners = _Corners()
    for j in range(wp.static(8)):
        d = wp.vec3i(j >> 2, (j >> 1) & 1, j & 1)
        corners[j] = read_distance(field, base + d)
    return _trilinear(corners, frac)


@wp.kernel(enable_backward=False)
def _bounds(v: wp.array[wp.vec3], f: wp.array[wp.vec3i], width: int, workers: int, extrema: wp.array[int]):
    i = wp.tid()
    low = wp.vec3(1.0e30)
    high = wp.vec3(-1.0e30)
    invalid = int(0)
    needs_wide = bool(False)
    for j in range(i, f.shape[0], workers):
        tri = f[j]
        for k in range(3):
            index = tri[k]
            if index < 0 or index >= v.shape[0]:
                invalid = 1
            else:
                point = v[index]
                if not wp.isfinite(point) or wp.max(wp.abs(point)) + float(width) >= 8388608.0:
                    invalid = 1
                else:
                    low = wp.min(low, point)
                    high = wp.max(high, point)
        if invalid == 0 and not needs_wide:
            needs_wide = wide_projection(v[tri[0]], v[tri[1]], v[tri[2]])
    if needs_wide:
        wp.atomic_max(extrema, 7, 1)
    if invalid != 0:
        wp.atomic_max(extrema, 6, 1)
    elif i < f.shape[0]:
        for k in range(3):
            wp.atomic_min(extrema, k, (int(wp.ceil(low[k])) - width) >> 3)
            wp.atomic_max(extrema, k + 3, (int(wp.floor(high[k])) + width) >> 3)


@wp.func
def _leaf_box(a: wp.vec3, b: wp.vec3, c: wp.vec3, width: int):
    low, high = limits(a, b, c, width)
    first = _shr(low, 3)
    return first, _shr(high, 3) - first + wp.vec3i(1)


def _make_mark(adaptive):
    @wp.kernel(enable_backward=False)
    def mark(
        v: wp.array[wp.vec3], f: wp.array[wp.vec3i], width: int, origin: wp.vec3i, shape: wp.vec3i, flags: wp.array[int]
    ):
        face, lane = wp.tid()
        tri = f[face]
        a, b, c = v[tri[0]], v[tri[1]], v[tri[2]]
        wide = bool(False)
        if wp.static(adaptive):
            wide = wide_projection(a, b, c)
        lo, dims = _leaf_box(a, b, c, width)
        rounding = (
            8.0 * 1.1920929e-7 * wp.max(1.0, wp.max(wp.max(wp.abs(a)), wp.max(wp.max(wp.abs(b)), wp.max(wp.abs(c)))))
        )
        radius = float(width) + 6.063 + rounding  # A leaf corner lies 3.5 * sqrt(3) from its center.
        for i in range(lane, dims[0] * dims[1] * dims[2], 32):
            p = _box_coord(lo, dims, i)
            center = wp.vec3(p * 8) + wp.vec3(3.5)
            if wp.static(adaptive):
                d2 = raster_distance_sq(center, a, b, c, wide)
            else:
                d2 = _distance_sq(center, a, b, c)
            if d2 <= radius * radius:
                wp.atomic_max(flags, _box_offset(p, origin, shape), 1)

    return mark


_mark = tuple(_make_mark(adaptive) for adaptive in (False, True))


@wp.kernel(enable_backward=False)
def _enumerate(directory: wp.array[int], origin: wp.vec3i, shape: wp.vec3i, coords: wp.array[wp.vec3i]):
    i = wp.tid()
    if directory[i + 1] != directory[i]:
        coords[directory[i]] = _box_coord(origin, shape, i)


# Each leaf axis spans at most 21 bits under _bounds' float32 coordinate limit.
# Relative row-major indices therefore fit in signed int64, even across empty space.
@wp.func
def _wide_key(p: wp.vec3i, origin: wp.vec3i, shape: wp.vec3i):
    q = p - origin
    return (wp.int64(q[0]) * wp.int64(shape[1]) + wp.int64(q[1])) * wp.int64(shape[2]) + wp.int64(q[2])


_MAX_PROPOSALS = (2**31 - 1) // 2  # Warp radix-sort storage has two slots per key.


@wp.kernel(enable_backward=False)
def _count_boxes(v: wp.array[wp.vec3], f: wp.array[wp.vec3i], width: int, counts: wp.array[wp.int64]):
    i = wp.tid()
    tri = f[i]
    _lo, dims = _leaf_box(v[tri[0]], v[tri[1]], v[tri[2]], width)
    plane = wp.int64(dims[0]) * wp.int64(dims[1])
    # Clamp before multiplying. Summing clamped counts for an int32 number
    # of triangles fits int64; an excessive local or total count is rejected.
    count = wp.int64(wp.static(_MAX_PROPOSALS + 1))
    if plane <= wp.int64(wp.static(_MAX_PROPOSALS)) // wp.int64(dims[2]):
        count = plane * wp.int64(dims[2])
    counts[i] = count


@wp.kernel(enable_backward=False)
def _emit_keys(
    v: wp.array[wp.vec3],
    f: wp.array[wp.vec3i],
    width: int,
    origin: wp.vec3i,
    shape: wp.vec3i,
    offsets: wp.array[wp.int64],
    keys: wp.array[wp.int64],
):
    face, lane = wp.tid()
    tri = f[face]
    lo, dims = _leaf_box(v[tri[0]], v[tri[1]], v[tri[2]], width)
    start = int(offsets[face])
    for j in range(lane, int(offsets[face + 1]) - start, 32):
        p = _box_coord(lo, dims, j)
        keys[start + j] = _wide_key(p, origin, shape)


@wp.kernel(enable_backward=False)
def _run_starts(keys: wp.array[wp.int64], flags: wp.array[int]):
    i = wp.tid()
    flags[i] = int(i == 0 or keys[i] != keys[i - 1])


@wp.kernel(enable_backward=False)
def _unique_leaves(
    keys: wp.array[wp.int64],
    offsets: wp.array[int],
    origin: wp.vec3i,
    shape: wp.vec3i,
    directory: wp.array[wp.int64],
    coords: wp.array[wp.vec3i],
):
    i = wp.tid()
    row = offsets[i]
    if offsets[i + 1] != row:
        key = keys[i]
        yz = key // wp.int64(shape[2])
        directory[row] = key
        coords[row] = origin + wp.vec3i(
            int(yz // wp.int64(shape[1])), int(yz % wp.int64(shape[1])), int(key % wp.int64(shape[2]))
        )


def _sorted_candidates(vertices, triangles, width, origin, shape, offsets, n):
    keys = wp.empty(2 * n, wp.int64)
    scratch = wp.zeros(2 * n, int)
    wp.launch(
        _emit_keys,
        (len(triangles), 32),
        [vertices, triangles, width, origin, shape, offsets, keys],
        record_tape=False,
    )
    radix_sort_pairs(keys, scratch, n)
    runs = scratch[: n + 1]
    wp.launch(_run_starts, n, [keys, runs], record_tape=False)
    runs, count = _scan_total(runs)
    if count * 16 >= 2**31:
        raise ValueError("voxelization exceeds signed 32-bit leaf mask addressing")
    directory = wp.empty(count, wp.int64)
    coords = wp.empty(count, wp.vec3i)
    wp.launch(_unique_leaves, n, [keys, runs, origin, shape, directory, coords], record_tape=False)
    return directory, coords


def _candidate_leaves(vertices, triangles, width, origin, shape, length, adaptive, signed):
    # Most scan domains need only a few MiB for a dense leaf directory.
    # Estimate triangle-local sort storage only when that directory is large
    # compared with both the input and the small-domain fast path.
    mandatory = length >= 2**31 - 1
    if not signed and (mandatory or length > max(1 << 20, 8 * len(triangles))):
        if len(triangles) >= 2**31 - 1:
            raise ValueError("too many triangles for sparse candidate offsets")
        offsets = wp.zeros(len(triangles) + 1, wp.int64)
        wp.launch(_count_boxes, len(triangles), [vertices, triangles, width, offsets], record_tape=False)
        offsets, n = _scan_total(offsets)
        # The radix double buffers use 24 bytes per proposal versus four per
        # dense slot. Allow additional space for offsets and unique keys.
        if mandatory or n <= length // 8:
            if n > _MAX_PROPOSALS:
                raise ValueError("triangle leaf boxes exceed the sparse candidate sort capacity")
            return _sorted_candidates(vertices, triangles, width, origin, shape, offsets, n)
    if mandatory:
        raise ValueError("voxelization's bounded leaf directory exceeds signed 32-bit addressing")
    directory = wp.zeros(length + 1, int)
    wp.launch(
        _mark[adaptive], (len(triangles), 32), [vertices, triangles, width, origin, shape, directory], record_tape=False
    )
    directory, count = _scan_total(directory)
    if count * 16 >= 2**31:
        raise ValueError("voxelization exceeds signed 32-bit leaf mask addressing")
    coords = wp.empty(count, wp.vec3i)
    wp.launch(_enumerate, length, [directory, origin, shape, coords], record_tape=False)
    return directory, coords


@wp.func
def _contact_face(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    closest: wp.array2d[int],
    page: int,
    col: int,
    face: int,
    p: wp.vec3d,
):
    # A zero float32 raster distance can be cancellation. Compare every
    # covering face at this site, even if its own raster distance was nonzero.
    old = wp.atomic_cas(closest, page, col, 2147483647, face)
    if old != 2147483647 and old != face:
        tri = faces[face]
        d2 = _distance_sq(p, wp.vec3d(vertices[tri[0]]), wp.vec3d(vertices[tri[1]]), wp.vec3d(vertices[tri[2]]))
        while old != face:
            tri = faces[old]
            other = _distance_sq(p, wp.vec3d(vertices[tri[0]]), wp.vec3d(vertices[tri[1]]), wp.vec3d(vertices[tri[2]]))
            if other < d2 or (other == d2 and old < face):
                break
            previous = wp.atomic_cas(closest, page, col, old, face)
            if previous == old:
                break
            old = previous


def _make_rasterize(sparse, witness):
    index_type = wp.int64 if sparse else wp.int32

    @wp.kernel(enable_backward=False)
    def rasterize(
        v: wp.array[wp.vec3],
        f: wp.array[wp.vec3i],
        width: int,
        origin: wp.vec3i,
        shape: wp.vec3i,
        directory: wp.array[index_type],
        candidate_masks: wp.array[wp.uint32],
        leaf_ids: wp.array[int],
        field: DistanceIndexGrid,
        fill: int,
        closest: wp.array2d[int],
    ):
        face, lane = wp.tid()
        tri = f[face]
        a, b, c = v[tri[0]], v[tri[1]], v[tri[2]]
        va, vb, vc = wp.vec3d(a), wp.vec3d(b), wp.vec3d(c)
        limit = wp.float64(width) * wp.float64(width)
        axis, u, sy, sz, ymin, ymax, zmin, zmax, lo, hi = strip_frame(a, b, c, width)
        for x in range(lo[0], hi[0] + 1):
            ly, lz, ny, nz = transverse_bounds(x, u, sy, sz, ymin, ymax, zmin, zmax, lo, hi)
            j = wp.int64(lane)
            while j < wp.int64(ny) * wp.int64(nz):
                p = unrotate(wp.vec3i(x, ly + int(j // wp.int64(nz)), lz + int(j % wp.int64(nz))), axis)
                # Compare before narrowing: two distances on opposite sides of the
                # band edge can round to exactly the same float32 payload.
                squared = _distance_sq(wp.vec3d(p), va, vb, vc)
                if squared <= limit:
                    d2 = float(squared)
                    if wp.static(sparse):
                        candidate = wp.lower_bound(directory, _wide_key(_shr(p, 3), origin, shape))
                    else:
                        candidate = directory[_box_offset(_shr(p, 3), origin, shape)]
                    slot = _local(p, 3)
                    if fill != 0:
                        r = _row(field, leaf_ids[candidate], slot)
                        page = int(r >> wp.int64(_PAGE_BITS))
                        col = int(r & wp.int64(262143))
                        if fill == 1:
                            wp.atomic_min(field.values, page, col, d2)
                        elif wp.static(witness) and field.values[page, col] == 0.0:
                            _contact_face(v, f, closest, page, col, face, wp.vec3d(p))
                        elif d2 == field.values[page, col]:
                            wp.atomic_min(closest, page, col, face)
                    else:
                        wp.atomic_or(
                            candidate_masks, candidate * 16 + (slot >> 5), wp.uint32(1) << wp.uint32(slot & 31)
                        )

                j += wp.int64(32)

    return rasterize


_rasterize = {
    (sparse, witness): _make_rasterize(sparse, witness) for sparse in (False, True) for witness in (False, True)
}


@wp.kernel(enable_backward=False)
def _sizes(masks: wp.array[wp.uint32], keep: wp.array[int], sizes: wp.array[wp.int64]):
    i = wp.tid()
    count = int(0)
    for word in range(16):
        count += wp.bit_count(masks[i * 16 + word])
    keep[i] = int(count != 0)
    sizes[i] = wp.int64(count)


@wp.kernel(enable_backward=False)
def _compact(
    coords: wp.array[wp.vec3i],
    masks: wp.array[wp.uint32],
    ids: wp.array[int],
    starts: wp.array[wp.int64],
    field: DistanceIndexGrid,
):
    i = wp.tid()
    leaf = ids[i]
    if ids[i + 1] != leaf:
        field.leaf_coords[leaf] = coords[i]
        field.leaf_offsets[leaf] = starts[i]
        prefix = int(0)
        for w in range(16):
            mask = masks[i * 16 + w]
            field.masks[leaf * 16 + w] = mask
            field.word_offsets[leaf * 16 + w] = wp.uint16(prefix)
            prefix += wp.bit_count(mask)


@wp.kernel(enable_backward=False)
def _finalize(values: wp.array2d[float]):
    p, i = wp.tid()
    values[p, i] = wp.sqrt(values[p, i])


@wp.kernel(enable_backward=False)
def _locate_closest(
    field: DistanceIndexGrid,
    closest: wp.array2d[int],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    barycentrics: wp.array2d[wp.vec2d],
):
    leaf, slot = wp.tid()
    row = _row(field, leaf, slot)
    if row != wp.int64(0):
        page, col = int(row >> wp.int64(_PAGE_BITS)), int(row & wp.int64(262143))
        face = faces[closest[page, col]]
        p = wp.vec3d(slot_coord(field.leaf_coords[leaf], slot))
        a, b, c = wp.vec3d(vertices[face[0]]), wp.vec3d(vertices[face[1]]), wp.vec3d(vertices[face[2]])
        # Test exact contact on the selected geometry. Even a nonzero raster
        # score can represent a coplanar sample after float32 cancellation.
        coplanar = wp.dot(wp.cross(b - a, c - a), p - a) == wp.float64(0)
        if coplanar and _distance_sq(p, a, b, c) == wp.float64(0):
            barycentrics[page, col] = wp.vec2d(wp.float64(-1))
        else:
            barycentrics[page, col] = _closest_weights(p, a, b, c)


@wp.kernel
def _evaluate_closest(
    field: DistanceIndexGrid,
    closest: wp.array2d[int],
    barycentrics: wp.array2d[wp.vec2d],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    width: float,
    values: wp.array2d[float],
):
    leaf, slot = wp.tid()
    row = _row(field, leaf, slot)
    if row == wp.int64(0):
        return
    page = int(row >> wp.int64(_PAGE_BITS))
    col = int(row & wp.int64(262143))
    weights = barycentrics[page, col]
    if weights[0] < wp.float64(0):
        values[page, col] = 0.0
        return
    face = faces[closest[page, col]]
    a, b, c = wp.vec3d(vertices[face[0]]), wp.vec3d(vertices[face[1]]), wp.vec3d(vertices[face[2]])
    p = wp.vec3d(slot_coord(field.leaf_coords[leaf], slot))
    # Distance is stationary along the selected simplex at its closest point.
    # Holding that point's barycentric weights fixed gives the envelope derivative.
    r = _residual(p, a, b, c, weights)
    d2 = wp.length_sq(r)
    if d2 == wp.float64(0):
        values[page, col] = 0.0
    elif d2 >= wp.float64(width) * wp.float64(width):
        values[page, col] = width
    else:
        values[page, col] = float(wp.sqrt(d2))


def _build_distances(vertices, triangles, half_width, layout, *, requires_grad=False, signed=False):
    if vertices.ndim != 1 or vertices.dtype != wp.vec3 or triangles.ndim != 1 or triangles.dtype != wp.vec3i:
        raise ValueError("vertices must be a one-dimensional vec3f array and triangles a one-dimensional vec3i array")
    if vertices.device != triangles.device:
        raise ValueError("vertices and triangles must reside on the same device")
    if layout not in ("tree", "hash"):
        raise ValueError("layout must be 'tree' or 'hash'")
    width = operator.index(half_width)
    if not 1 <= width < 2**23:
        raise ValueError("half_width must be a positive integer below 2**23")
    device = vertices.device
    field = DistanceIndexGrid()
    zero = wp.vec3i(0)
    origin, shape = zero, zero
    nleaf = nactive = ncandidate = 0
    with wp.ScopedDevice(device):
        empty_int = wp.empty(0, int)
        empty_masks = wp.empty(0, wp.uint32)
        if len(triangles):
            extrema = wp.array([2**31 - 1] * 3 + [-(2**31)] * 3 + [0, 0], dtype=int)
            workers = min(16384, len(triangles))
            wp.launch(_bounds, workers, [vertices, triangles, width, workers, extrema], record_tape=False)
            bounds = extrema.numpy().astype(np.int64)
            if bounds[6]:
                raise ValueError(
                    "invalid triangle index or vertex outside the finite float32 unit lattice (abs(x) + width < 2**23)"
                )
            adaptive = bool(bounds[7])
            origin = wp.vec3i(*bounds[:3])
            extent = bounds[3:6] - bounds[:3] + 1
            if signed and int(extent[0]) * int(extent[1]) * 64 >= 2**31 - 1:
                raise ValueError("signed voxelization exceeds 32-bit XY column addressing")
            length = math.prod(map(int, extent))
            shape = wp.vec3i(*extent)
            directory, candidates = _candidate_leaves(
                vertices, triangles, width, origin, shape, length, adaptive, signed
            )
            ncandidate = len(candidates)
            rasterize = _rasterize[directory.dtype == wp.int64, False]
            masks = wp.zeros(ncandidate * 16, wp.uint32)
            wp.launch(
                rasterize,
                (len(triangles), 32),
                [vertices, triangles, width, origin, shape, directory, masks, empty_int, field, 0, None],
                record_tape=False,
            )
            ids, starts = wp.zeros(ncandidate + 1, int), wp.zeros(ncandidate + 1, wp.int64)
            wp.launch(_sizes, ncandidate, [masks, ids, starts], record_tape=False)
            array_scan(ids, ids, inclusive=False)
            array_scan(starts, starts, inclusive=False)
            nleaf, nactive = int(ids[-1:].numpy()[0]), int(starts[-1:].numpy()[0])
        if signed and nleaf * 512 > 2**31 - 1:
            raise ValueError("signed voxelization exceeds 32-bit value block addressing")
        field.active_count = nactive
        field.leaf_coords = wp.empty(nleaf, wp.vec3i)
        field.masks = wp.empty(nleaf * 16, wp.uint32)
        field.word_offsets = wp.empty(nleaf * 16, wp.uint16)
        field.leaf_offsets = wp.empty(nleaf, wp.int64)
        if ncandidate:
            wp.launch(_compact, ncandidate, [candidates, masks, ids, starts, field], record_tape=False)
            del candidates, masks, starts
        field.directory = _build_directory(field.leaf_coords, layout)
        page_width = min(nactive + 1, _PAGE_SIZE)
        pages = (nactive + page_width) // page_width
        field.values = wp.full(
            (pages, page_width),
            float(width) ** 2,
            dtype=float,
            requires_grad=requires_grad and not vertices.requires_grad,
        )
        if nactive:
            wp.launch(
                rasterize,
                (len(triangles), 32),
                [vertices, triangles, width, origin, shape, directory, empty_masks, ids, field, 1, None],
                record_tape=False,
            )
        if vertices.requires_grad:
            values = wp.full((pages, page_width), float(width), dtype=float, requires_grad=True)
            if nactive:
                closest = wp.full((pages, page_width), 2**31 - 1, dtype=int)
                wp.launch(
                    _rasterize[directory.dtype == wp.int64, True],
                    (len(triangles), 32),
                    [vertices, triangles, width, origin, shape, directory, empty_masks, ids, field, 2, closest],
                    record_tape=False,
                )
                barycentrics = wp.empty((pages, page_width), dtype=wp.vec2d)
                wp.launch(
                    _locate_closest,
                    (nleaf, 512),
                    [field, closest, vertices, triangles],
                    [barycentrics],
                    record_tape=False,
                )
                wp.launch(
                    _evaluate_closest,
                    (nleaf, 512),
                    [field, closest, barycentrics, vertices, triangles, float(width)],
                    [values],
                )
            field.values = values
        else:
            wp.launch(_finalize, field.values.shape, [field.values], record_tape=False)
    return field, origin, shape


def mesh_to_udf(
    vertices: wp.array[wp.vec3],
    triangles: wp.array[wp.vec3i],
    half_width: int = 3,
    *,
    layout: str = "tree",
    requires_grad: bool = False,
) -> DistanceIndexGrid:
    """Voxelize an open or closed triangle surface as an unsigned distance index grid.

    Vertices are in voxel coordinates. Integer lattice sites at distance at most
    `half_width` are active. All other sites read +half_width. Face orientation
    is irrelevant and zero-area triangles contribute their segments or points.
    Compact meshes use a dense temporary leaf directory. Separated components can
    use sorted triangle-local candidate keys, bounded by radix-sort capacity. Construction
    performs host readbacks for validation and allocation. Pass requires_grad=True
    to optimize the resulting sampled distances, including the shared background
    row. If vertices require gradients, Tape differentiates the selected triangle
    distance at each active site. Topology and closest-face choices are discrete.
    Ties in the rasterized distance select the lowest face ID. At apparent
    contact, float64 distances determine the closest face before the ID
    tie-break. The selected distance is evaluated in float64 and returned in
    float32. Contact and truncation have zero derivative.
    """
    return _build_distances(vertices, triangles, half_width, layout, requires_grad=requires_grad)[0]


@wp.func
def _orient(a: wp.vec3d, b: wp.vec3d, x: wp.float64, y: wp.float64):
    return (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])


@wp.func
def _inclusive(a: wp.vec3d, b: wp.vec3d, e: wp.float64):
    # Top-left ownership gives a shared projected edge exactly one incident triangle.
    return e > wp.float64(0) or (e == wp.float64(0) and (b[1] > a[1] or (b[1] == a[1] and b[0] < a[0])))


@wp.kernel(enable_backward=False)
def _crossings(
    v: wp.array[wp.vec3],
    f: wp.array[wp.vec3i],
    origin: wp.vec3i,
    shape: wp.vec3i,
    fill: int,
    cursors: wp.array[wp.int64],
    events: wp.array[int],
):
    tri = f[wp.tid()]
    a, b, c = wp.vec3d(v[tri[0]]), wp.vec3d(v[tri[1]]), wp.vec3d(v[tri[2]])
    area = _orient(a, b, c[0], c[1])
    if area == wp.float64(0):
        return
    if area < wp.float64(0):
        t = b
        b = c
        c = t
        area = -area
    low, high = limits(wp.vec3(a), wp.vec3(b), wp.vec3(c), 0)
    for x in range(low[0], high[0] + 1):
        for y in range(low[1], high[1] + 1):
            fx, fy = wp.float64(x), wp.float64(y)
            ea, eb, ec = _orient(b, c, fx, fy), _orient(c, a, fx, fy), _orient(a, b, fx, fy)
            if _inclusive(b, c, ea) and _inclusive(c, a, eb) and _inclusive(a, b, ec):
                col = (x - origin[0] * 8) * (shape[1] * 8) + y - origin[1] * 8
                idx = wp.atomic_add(cursors, col, wp.int64(1))
                if fill:
                    z = (ea * a[2] + eb * b[2] + ec * c[2]) / area
                    events[int(idx)] = int(wp.ceil(z))


@wp.func
def _sign(p: wp.vec3i, origin: wp.vec3i, shape: wp.vec3i, offsets: wp.array[wp.int64], events: wp.array[int]):
    col = (p[0] - 8 * origin[0]) * (8 * shape[1]) + p[1] - 8 * origin[1]
    inside = int(0)
    for i in range(int(offsets[col]), int(offsets[col + 1])):
        if events[i] <= p[2]:
            inside ^= 1
    return 1 - 2 * inside


@wp.kernel
def _sign_values(
    field: DistanceIndexGrid,
    origin: wp.vec3i,
    shape: wp.vec3i,
    offsets: wp.array[wp.int64],
    events: wp.array[int],
    values: wp.array[float],
):
    i = wp.tid()
    slot = i & 511
    p = field.leaf_coords[i >> 9] * 8 + wp.vec3i(slot >> 6, (slot >> 3) & 7, slot & 7)
    values[i] = float(_sign(p, origin, shape, offsets, events)) * _read_row(field, _row(field, i >> 9, slot))


@wp.kernel(enable_backward=False)
def _sign_tiles(
    origin: wp.vec3i, shape: wp.vec3i, offsets: wp.array[wp.int64], events: wp.array[int], signs: wp.array[wp.int8]
):
    i = wp.tid()
    leaf = _box_coord(origin, shape, i)
    signs[i] = wp.int8(_sign(leaf * 8 + wp.vec3i(4), origin, shape, offsets, events))


def mesh_to_sdf(
    vertices: wp.array[wp.vec3], triangles: wp.array[wp.vec3i], half_width: int = 3, *, layout: str = "tree"
) -> ValueField:
    """Build a signed float value field from a closed triangle surface.

    Negative values are inside (odd ray-crossing parity); positive values are outside.
    The supplied triangles must bound a solid. This function does not close holes
    or check manifoldness. Use :func:`mesh_to_udf` for open surfaces. Coordinates
    and truncation width use voxel units. A sign per inactive leaf preserves the
    deep interior, while stored leaves carry 512 directly addressable float values.
    The bounded XY crossing table and leaf sign tiles are included in construction.
    If vertices require gradients, Tape differentiates the selected, unsaturated
    distances with parity and topology held fixed (as in :func:`mesh_to_udf`).
    """
    field, origin, shape = _build_distances(vertices, triangles, half_width, layout, signed=True)
    device = vertices.device
    with wp.ScopedDevice(device):
        grid = _blocks_from_directory(field.leaf_coords, field.directory)
        values = wp.empty(512 * len(field.leaf_coords), float, requires_grad=vertices.requires_grad)
        if not len(triangles):
            return value_field(grid, values, float(half_width))
        column_count = int(shape[0]) * int(shape[1]) * 64
        offsets = wp.zeros(column_count + 1, wp.int64)
        empty = wp.empty(0, int)
        wp.launch(
            _crossings, len(triangles), [vertices, triangles, origin, shape, 0, offsets, empty], record_tape=False
        )
        offsets, nhits = _scan_total(offsets)
        if nhits >= 2**31:
            raise ValueError("signed voxelization exceeds 32-bit crossing-event addressing")
        events = wp.empty(nhits, int)
        cursors = wp.clone(offsets)
        wp.launch(
            _crossings, len(triangles), [vertices, triangles, origin, shape, 1, cursors, events], record_tape=False
        )
        if len(values):
            wp.launch(
                _sign_values,
                len(values),
                [field, origin, shape, offsets, events],
                [values],
                record_tape=vertices.requires_grad,
            )
        signs = wp.empty(math.prod(int(x) for x in shape), wp.int8)
        wp.launch(_sign_tiles, len(signs), [origin, shape, offsets, events, signs], record_tape=False)
        return value_field(
            grid, values, float(half_width), tile_signs=signs, tile_origin=tuple(origin), tile_shape=tuple(shape)
        )
