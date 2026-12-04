# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Group input point IDs by voxel and scatter reproducible positions in active voxels."""

import operator
from typing import Any

import warp as wp
from warp.utils import radix_sort_pairs

from ._array import _check_strides
from .active_morphology import dilate_topology
from .dual import dual_grid
from .grid import Grid, _round_voxel_component, build_from_voxels, voxel_index
from .topology import active_voxels


@wp.kernel(enable_backward=False)
def _point_voxels(points: wp.array[Any], floor: bool, coords: wp.array[wp.vec3i], error: wp.array[int]):
    i = wp.tid()
    p = wp.vec3d(points[i])
    c = wp.vec3i()
    for axis in range(wp.static(3)):
        x = p[axis]
        anchor = wp.floor(x) if floor else _round_voxel_component(x)
        if not (wp.float64(-2147483648) <= anchor and anchor <= wp.float64(2147483647)):
            wp.atomic_or(error, 0, 1)
            return
        c[axis] = int(anchor)
    coords[i] = c


@wp.kernel(enable_backward=False)
def _point_ranks(grid: Grid, coords: wp.array[wp.vec3i], ranks: wp.array[int], ids: wp.array[int]):
    i = wp.tid()
    ranks[i] = voxel_index(grid, coords[i])
    ids[i] = i


@wp.kernel(enable_backward=False)
def _point_offsets(ranks: wp.array[int], count: int, offsets: wp.array[int]):
    i = wp.tid()
    rank = ranks[i]
    if i == 0 or rank != ranks[i - 1]:
        offsets[rank] = i
    if i == count - 1:
        offsets[offsets.shape[0] - 1] = count


def _check_points(points):
    if not isinstance(points, wp.array) or points.ndim != 1 or points.dtype not in (wp.vec3, wp.vec3d, wp.vec3i):
        raise ValueError("points must be a 1D vec3f, vec3d or vec3i array")
    _check_strides(points.shape, points.dtype, points.strides)


def _anchors(points, floor):
    if not len(points):
        return wp.empty(0, wp.vec3i, device=points.device)
    coords = points
    if points.dtype != wp.vec3i:
        coords = wp.empty(len(points), wp.vec3i, device=points.device)
        error = wp.zeros(1, int, device=points.device)
        wp.launch(_point_voxels, len(points), [points, floor, coords, error], device=points.device, record_tape=False)
        if error.numpy()[0]:
            raise ValueError("point anchors must be finite signed 32-bit voxel coordinates")
    return coords


def build_from_points(points: wp.array, *, support: str = "voxel", layout: str = "tree") -> Grid:
    """Build a grid covering the requested interpolation support of continuous points.

    Coordinates are in voxel units. "voxel" activates one nearest voxel center
    per point, with half ties toward positive infinity as in bin_points. "linear"
    activates the eight corners of the enclosing cell. "bezier" activates the
    27 sites around the nearest center for the quadratic feature basis. Support
    includes corners of zero weight at a knot. The integer anchors must fit
    int32. Neighbor coordinates beyond its limits are clipped. Duplicate points
    and overlapping supports share voxels. Topology construction is discrete.
    """
    _check_points(points)
    if support not in ("voxel", "linear", "bezier"):
        raise ValueError("support must be 'voxel', 'linear' or 'bezier'")
    anchors = build_from_voxels(_anchors(points, support == "linear"), layout)
    if support == "linear":
        return dual_grid(anchors)
    if support == "bezier":
        return dilate_topology(anchors)
    return anchors


def bin_points(points: wp.array, *, layout: str = "tree") -> tuple[Grid, wp.array, wp.array]:
    """Group point IDs into contiguous runs at their nearest voxel centers.

    Input is a flat Warp vec3f, vec3d or vec3i array in voxel coordinates.
    Each voxel owns [center - 0.5, center + 0.5) along each axis. Rounded
    coordinates must fit int32. Repeated positions retain distinct input IDs.

    Returns the occupied grid, int32 offsets of length grid.active_count + 1,
    and the input IDs grouped by voxel rank. The IDs within each run are in
    ascending input order. Integer assignments and ordering are discrete.
    """
    _check_points(points)
    n, device = len(points), points.device
    # Warp radix_sort_pairs uses the second half of each array as scratch.
    if 2 * n > 2**31 - 1:
        raise ValueError("point sort exceeds signed 32-bit addressing")
    coords = _anchors(points, False)
    grid = build_from_voxels(coords, layout)
    if not n:
        return grid, wp.zeros(1, int, device=device), wp.empty(0, int, device=device)
    ranks = wp.empty(2 * n, int, device=device)
    ids = wp.empty_like(ranks)
    wp.launch(_point_ranks, n, [grid, coords, ranks, ids], device=device, record_tape=False)
    radix_sort_pairs(ranks, ids, n)
    offsets = wp.empty(grid.active_count + 1, int, device=device)
    wp.launch(_point_offsets, n, [ranks, n, offsets], device=device, record_tape=False)
    # Release the sort scratch. The caller retains only the n returned IDs.
    return grid, offsets, wp.clone(ids[:n])


@wp.func
def point_range(grid: Grid, offsets: wp.array[int], voxel: wp.vec3i) -> wp.vec2i:
    """Return the half-open interval of binned point IDs at voxel, or (0, 0) if absent."""
    rank = voxel_index(grid, voxel)
    if rank < 0:
        return wp.vec2i(0)
    return wp.vec2i(offsets[rank], offsets[rank + 1])


@wp.kernel(enable_backward=False)
def _pack_offsets(points: wp.array[Any], coords: wp.array[wp.vec3i], levels: int, packed: wp.array[Any]):
    i = wp.tid()
    p = wp.vec3d(points[i])
    c = wp.vec3d(coords[i])
    code = wp.vec3i()
    for axis in range(wp.static(3)):
        # Scale the signed residual first. Adding 0.5 first can round the
        # predecessor of the upper cell face into the next voxel.
        code[axis] = int(wp.floor((p[axis] - c[axis]) * wp.float64(levels))) + levels // 2
    packed[i] = type(packed[i])(code)


def quantize_point_offsets(points: wp.array, *, bits: int = 8) -> wp.array:
    """Encode positions relative to their nearest voxel centers using 3 or 6 bytes per point.

    Points follow the coordinate and half-tie conventions of bin_points. The
    result has the same order as the input, so grouped point IDs can also index
    colors, learned features and the packed offsets. Each component identifies
    one of 2**bits equal subintervals of [-0.5, 0.5). decode_point_offset
    returns its midpoint, with an absolute error of at most 2**(-bits-1) voxels.
    Quantization and cell assignment are discrete.
    """
    _check_points(points)
    bits = operator.index(bits)
    if bits not in (8, 16):
        raise ValueError("bits must be 8 or 16")
    coords = _anchors(points, False)
    packed = wp.empty(len(points), wp.vec3ub if bits == 8 else wp.vec3us, device=points.device)
    if len(points):
        wp.launch(
            _pack_offsets, len(points), [points, coords, 1 << bits, packed], device=points.device, record_tape=False
        )
    return packed


@wp.func
def decode_point_offset(voxel: wp.vec3i, offset: wp.vec3ub) -> wp.vec3d:
    """Recover the center of an 8-bit subvoxel in double-precision index space."""
    return wp.vec3d(voxel) + ((wp.vec3d(offset) + wp.vec3d(0.5)) / wp.float64(256.0) - wp.vec3d(0.5))


@wp.func
def decode_point_offset(voxel: wp.vec3i, offset: wp.vec3us) -> wp.vec3d:
    """Recover the center of a 16-bit subvoxel in double-precision index space."""
    return wp.vec3d(voxel) + ((wp.vec3d(offset) + wp.vec3d(0.5)) / wp.float64(65536.0) - wp.vec3d(0.5))


@wp.kernel(enable_backward=False)
def _scatter(coords: wp.array[wp.vec3i], per_voxel: int, seed: int, out: wp.array[wp.vec3d]):
    i = wp.tid()
    c = coords[i // per_voxel]
    # Coordinate-keyed randomness is independent of directory layout and rank order.
    state = wp.rand_init(seed, c[0])
    state = wp.rand_init(int(state), c[1])
    state = wp.rand_init(int(state), c[2])
    state = wp.rand_init(int(state), i % per_voxel)
    p = wp.vec3d(c)
    for axis in range(wp.static(3)):
        # All 21 fractional bits survive addition to an arbitrary int32 coordinate.
        u = wp.randu(state) >> wp.uint32(11)
        p[axis] = p[axis] + (wp.float64(u) / wp.float64(2097152.0) - wp.float64(0.5))
    out[i] = p


def scatter_points(grid: Grid, points_per_voxel: int = 1, *, seed: int = 1234) -> wp.array:
    """Scatter uniformly inside each active voxel and return flat vec3d index positions.

    Each rank owns points_per_voxel consecutive output positions. A fixed seed
    gives the same positions per voxel across layouts and input orderings.
    Each axis uses 21 uniformly spaced fractional bits, preserving ownership
    throughout the signed 32-bit lattice. Empty grids return an empty array.
    """
    count = operator.index(points_per_voxel)
    seed = operator.index(seed)
    if not 1 <= count <= 2**31 - 1 or not -(2**31) <= seed < 2**31:
        raise ValueError("points_per_voxel must be positive and both count and seed must fit int32")
    n = count * grid.active_count
    if n > 2**31 - 1:
        raise ValueError("scattered point count exceeds signed 32-bit addressing")
    out = wp.empty(n, wp.vec3d, device=grid.leaf_coords.device)
    if n:
        wp.launch(_scatter, n, [active_voxels(grid), count, seed, out], device=out.device, record_tape=False)
    return out
