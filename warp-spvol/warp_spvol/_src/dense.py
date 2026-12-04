# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Transfer feature arrays between active voxel ranks, coordinate lists and dense boxes."""

import operator
from typing import Any

import warp as wp

from warp_spvol._src.field import IndexMap, feature_row
from warp_spvol._src.grid import Grid, rank_from_address, slot_coord
from warp_spvol._src.topology import _bound, _voxel_source_indices

from ._array import _check_strides, _check_voxel_coords, _in_box


@wp.func
def _rank_in_box(grid: Grid, slot: int, lower: wp.vec3i, upper: wp.vec3i):
    p = slot_coord(grid.leaf_coords[slot >> 9], slot)
    if not _in_box(p, lower, upper):
        return wp.vec4i(-1)
    local = p - lower
    return wp.vec4i(local[0], local[1], local[2], rank_from_address(grid, slot))


@wp.kernel
def _from_dense(grid: Grid, lower: wp.vec3i, upper: wp.vec3i, dense: wp.array4d[Any], features: wp.array2d[Any]):
    cell = _rank_in_box(grid, wp.tid(), lower, upper)
    if cell[3] >= 0:
        for c in range(features.shape[1]):
            features[cell[3], c] = dense[cell[0], cell[1], cell[2], c]


@wp.kernel
def _to_dense(grid: Grid, lower: wp.vec3i, upper: wp.vec3i, features: wp.array2d[Any], dense: wp.array4d[Any]):
    cell = _rank_in_box(grid, wp.tid(), lower, upper)
    if cell[3] >= 0:
        for c in range(features.shape[1]):
            dense[cell[0], cell[1], cell[2], c] = features[cell[3], c]


@wp.kernel
def _indexed_to_dense(view: IndexMap, lower: wp.vec3i, features: wp.array2d[Any], dense: wp.array4d[Any]):
    x, y, z = wp.tid()
    row = feature_row(view, lower + wp.vec3i(x, y, z))
    for c in range(features.shape[1]):
        dense[x, y, z, c] = features[row, c]


def _box(origin, shape):
    lo = _bound(origin)
    try:
        shape = tuple(operator.index(i) for i in shape)
    except TypeError as error:
        raise ValueError("shape must contain three integer extents") from error
    if len(shape) != 3 or any(n < 0 or n >= 2**31 for n in shape):
        raise ValueError("shape must contain three nonnegative int32 extents")
    hi = tuple(int(lo[i]) + max(0, shape[i] - 1) for i in range(3))
    if max(hi) >= 2**31:
        raise ValueError("the requested box extends past int32 voxel coordinates")
    return shape, lo, wp.vec3i(*hi)


def inject_from_dense(grid: Grid, dense: wp.array, *, origin=(0, 0, 0)) -> wp.array:
    """Gather an XYZC array into one row per active voxel in compact rank order.

    `origin` is the integer coordinate of dense[0, 0, 0]. Active voxels
    outside the box receive zero. The result has shape (active_count, C)
    and preserves the input element type. Use C=1 for a scalar field.
    """
    device = grid.leaf_coords.device
    if not isinstance(dense, wp.array) or dense.ndim != 4 or dense.device != device:
        raise ValueError("dense must be a 4D channel-last Warp array on the grid device")
    _, lo, hi = _box(origin, dense.shape[:3])
    shape = (int(grid.active_count), dense.shape[3])
    _check_strides(dense.shape, dense.dtype, dense.strides)
    _check_strides(shape, dense.dtype)
    features = wp.zeros(shape, dense.dtype, device=device, requires_grad=dense.requires_grad)
    if dense.size and features.size:
        wp.launch(_from_dense, len(grid.leaf_coords) * 512, [grid, lo, hi, dense], [features], device=device)
    return features


def inject_to_dense(source, features: wp.array, shape, *, origin=(0, 0, 0)) -> wp.array:
    """Materialize features in the integer box starting at origin with the given XYZ shape.

    Features have shape (rows, C). For a Grid, rows are compact active ranks
    and missing voxels receive zero. For an IndexMap, all samples resolve to
    external rows, including the background. Tape then sums gradients into
    every shared row. The new array has the same element type and shape
    (shape[0], shape[1], shape[2], C). Active voxels outside the box are clipped.
    """
    if isinstance(source, IndexMap.instance_type):
        grid = source.grid
        indexed = True
    elif isinstance(source, Grid.instance_type):
        grid = source
        indexed = False
    else:
        raise TypeError("source must be a Grid or IndexMap")
    device = grid.leaf_coords.device
    if not isinstance(features, wp.array) or features.ndim != 2 or features.device != device:
        raise ValueError("features must be a 2D Warp array on the grid device")
    if indexed and features.shape[0] < int(source.feature_count):
        raise ValueError("features must include all rows referenced by the index map")
    if not indexed and features.shape[0] != int(grid.active_count):
        raise ValueError("features must have exactly one row per active voxel")
    shape, lo, hi = _box(origin, shape)
    dense_shape = (*shape, features.shape[1])
    _check_strides(features.shape, features.dtype, features.strides)
    _check_strides(dense_shape, features.dtype)
    allocate = wp.empty if indexed else wp.zeros
    dense = allocate(dense_shape, features.dtype, device=device, requires_grad=features.requires_grad)
    if dense.size:
        if indexed:
            wp.launch(_indexed_to_dense, shape, [source, lo, features], [dense], device=device)
        elif grid.active_count:
            wp.launch(_to_dense, len(grid.leaf_coords) * 512, [grid, lo, hi, features], [dense], device=device)
    return dense


@wp.kernel
def _inject_rows(source: wp.array[int], values: wp.array[Any], initial: wp.array[Any], out: wp.array[Any]):
    i = wp.tid()
    row = source[i]
    if row >= 0:
        out[i] = values[row]
    else:
        out[i] = initial[wp.min(i, initial.shape[0] - 1)]


@wp.kernel
def _inject_channels(source: wp.array[int], values: wp.array2d[Any], initial: wp.array2d[Any], out: wp.array2d[Any]):
    i, c = wp.tid()
    row = source[i]
    if row >= 0:
        out[i, c] = values[row, c]
    else:
        out[i, c] = initial[wp.min(i, initial.shape[0] - 1), c]


def inject_from_voxels(grid: Grid, voxels: wp.array, values: wp.array, *, initial=None, default_value=0) -> wp.array:
    """Assign samples at integer coordinates and return features in the grid's compact active order.

    Supply a 1D array of vec3i coordinates and one value or row of channels per coordinate.
    Inactive coordinates are ignored. For repeated coordinates the last input sample wins.
    Unmatched active ranks copy the corresponding row of initial, or use default_value.
    The returned array is new. Tape routes each adjoint to the selected sample or initial row.
    """
    device = grid.leaf_coords.device
    _check_voxel_coords(voxels, device, "voxels")
    if (
        not isinstance(values, wp.array)
        or values.ndim not in (1, 2)
        or len(values) != len(voxels)
        or values.device != device
    ):
        raise ValueError("values must have one row per coordinate on the grid device")
    shape = (int(grid.active_count), *values.shape[1:])
    _check_strides(values.shape, values.dtype, values.strides)
    _check_strides(shape, values.dtype)
    if initial is not None and (
        not isinstance(initial, wp.array)
        or initial.shape != shape
        or initial.dtype != values.dtype
        or initial.device != device
    ):
        raise ValueError("initial must match the destination shape, element type and device")
    if initial is not None:
        _check_strides(initial.shape, initial.dtype, initial.strides)
    grad = values.requires_grad or (initial is not None and initial.requires_grad)
    out = wp.empty(shape, values.dtype, device=device, requires_grad=grad)
    if out.size:
        if initial is None:
            initial = wp.full((1, *shape[1:]), default_value, dtype=values.dtype, device=device)
        source = _voxel_source_indices(grid, voxels)
        wp.launch(
            _inject_rows if values.ndim == 1 else _inject_channels,
            shape,
            [source, values, initial],
            [out],
            device=device,
        )
    return out
