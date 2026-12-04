# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Point sampling and its transpose on resident single-grid features."""

from functools import cache
from typing import Any

import warp as wp

from ._array import _check_strides
from .field import IndexMap, _cell_floor, _cell_origin, _corner_address, _in_lattice
from .grid import Grid, rank_from_address, voxel_address, voxel_index

_TAPS = {"nearest": 1, "linear": 8, "bezier": 27}


@wp.func
def _weight(f: Any, i: int, bezier: bool):
    if not bezier:
        if i == 0:
            return 1.0 - f
        return f
    if i == 1:
        return 1.5 - 2.0 * f * f
    if i == 0:
        u = 0.5 - f
        return u * u
    u = 0.5 + f
    return u * u


@wp.func
def _tap_weight(x: Any, y: Any, z: Any, offset: wp.vec3i, bezier: bool):
    return _weight(x, offset[0], bezier) * _weight(y, offset[1], bezier) * _weight(z, offset[2], bezier)


@wp.func
def _nearest_active(grid: Grid, x: wp.vec3):
    if not _in_lattice(x):
        return -1
    base = _cell_origin(x)
    slot = voxel_address(grid, base)
    f = wp.vec3d(x) - wp.vec3d(base)
    rank = int(-1)
    distance = wp.float64(4)
    for tap in range(wp.static(8)):
        # fVDB visits z forward then backward in successive y rows. A strict
        # comparison gives the first active corner precedence at equal distance.
        d = wp.vec3i(tap >> 2, (tap >> 1) & 1, (tap ^ (tap >> 1)) & 1)
        delta = wp.vec3d(d) - f
        d2 = wp.dot(delta, delta)
        if d2 < distance:
            candidate = rank_from_address(grid, _corner_address(grid, base, slot, d))
            if candidate >= 0:
                rank = candidate
                distance = d2
    return rank


@cache
def _make_transfer(deposit, spatial):
    jets = wp.JetSpace(3) if spatial else None

    @wp.kernel(module="unique")
    def transfer(
        grid: Grid,
        rows: wp.array[int],
        background: int,
        points: wp.array[wp.vec3],
        features: wp.array2d[float],
        taps: int,
        out: wp.array2d[float],
        gradient: wp.array2d[wp.vec3],
    ):
        i, tap = wp.tid()
        x = points[i]
        rank = int(-1)
        w = float(1.0)
        dw = wp.vec3(0.0)
        bezier = taps == 27
        # At 2**31 the left Bezier neighbor is still on the signed lattice.
        if taps == 1:
            rank = _nearest_active(grid, x)
        elif wp.isfinite(x) and wp.min(x) >= -2147483648.0 and wp.max(x) <= 2147483648.0:
            size = wp.where(bezier, 3, 2)
            offset = wp.vec3i(tap / (size * size), (tap / size) % size, tap % size)
            shift = wp.where(bezier, wp.float64(0.5), wp.float64(0))
            center = _cell_floor(wp.vec3d(x) + wp.vec3d(shift))
            frac = wp.vec3(wp.vec3d(x) - wp.vec3d(center))
            q = center + wp.vec3l(offset) - wp.vec3l(wp.int64(wp.where(bezier, 1, 0)))
            if wp.min(q) >= wp.int64(-2147483648) and wp.max(q) <= wp.int64(2147483647):
                rank = voxel_index(grid, wp.vec3i(q))
            if wp.static(spatial):
                fx, fy, fz = jets.seed(frac[0], frac[1], frac[2])
                weight = _tap_weight(fx, fy, fz, offset, bezier)
                w = float(weight.value)
                dw = wp.vec3(weight.grad)
            else:
                w = _tap_weight(frac[0], frac[1], frac[2], offset, bezier)
        elif tap == 0:
            w = wp.where(bezier, 8.0, 1.0)
        else:
            return
        row = background
        if rank >= 0:
            row = rank
            if rows.shape[0]:
                row = rows[rank]
        if row >= 0:
            for c in range(features.shape[1]):
                if wp.static(deposit):
                    wp.atomic_add(out, row, c, w * features[i, c])
                elif taps == 1:
                    out[i, c] = features[row, c]
                else:
                    value = features[row, c]
                    wp.atomic_add(out, i, c, w * value)
                    if wp.static(spatial):
                        wp.atomic_add(gradient, i, c, dw * value)

    return transfer


def _transfer(source, points, features, mode, deposit=False, spatial=False):
    if isinstance(source, IndexMap.instance_type):
        grid, rows = source.grid, source.active_rows
        background, count = int(source.background_row), int(source.feature_count)
    elif isinstance(source, Grid.instance_type):
        grid, rows = source, None
        background, count = -1, int(grid.active_count)
    else:
        raise TypeError("expected a Grid or IndexMap")
    device = grid.leaf_coords.device
    taps = _TAPS.get(mode)
    if taps is None:
        raise ValueError("mode must be 'nearest', 'linear', or 'bezier'")
    if not isinstance(points, wp.array) or points.dtype != wp.vec3 or points.ndim != 1 or points.device != device:
        raise ValueError("points must be a 1D vec3f array on the grid device")
    if (
        not isinstance(features, wp.array)
        or features.dtype != wp.float32
        or features.ndim != 2
        or features.device != device
    ):
        raise ValueError("features must be a 2D float32 array on the grid device")
    if deposit:
        if features.shape[0] != len(points):
            raise ValueError("deposit requires one feature row per point")
    elif features.shape[0] < count or (background < 0 and features.shape[0] != count):
        raise ValueError("sample requires one row per active voxel or every row referenced by the index map")
    shape = (count if deposit else len(points), features.shape[1])
    _check_strides(points.shape, points.dtype, points.strides)
    _check_strides(shape, features.dtype)
    _check_strides(features.shape, features.dtype, features.strides)
    requires_grad = features.requires_grad or points.requires_grad
    gradient = None
    if spatial:
        _check_strides(shape, wp.vec3)
        gradient = wp.zeros(shape, wp.vec3, device=device, requires_grad=requires_grad)
    out = wp.zeros(shape, float, device=device, requires_grad=requires_grad)
    if out.size and len(points):
        wp.launch(
            _make_transfer(deposit, spatial),
            (len(points), taps),
            [grid, rows, background, points, features, taps],
            [out, gradient],
            device=device,
        )
    return (out, gradient) if spatial else out


def sample_features(source, points: wp.array, features: wp.array, *, mode: str = "linear") -> wp.array:
    """Sample float32 feature rows at vec3f positions in voxel coordinates.

    The result has shape (points, channels). A Grid uses one row per active
    voxel and zero padding. An IndexMap uses at least feature_count external rows
    and reads its background row for missing voxels. Nearest mode selects the
    closest active corner of the enclosing voxel cube, using the fVDB traversal
    order on ties. A cube with no active corners returns the padding. The
    position derivative of this discrete choice is zero. Linear interpolation uses
    eight neighbors. fVDB's Bezier basis uses 27 neighbors and sums to two per
    axis, giving a constant field a gain of eight. Tape differentiates both
    features and positions with fixed topology. Nonfinite points use padding.
    """
    return _transfer(source, points, features, mode)


def sample_features_with_grad(
    source, points: wp.array, features: wp.array, *, mode: str = "linear"
) -> tuple[wp.array, wp.array]:
    """Sample features and their spatial derivatives together in voxel coordinates.

    Both outputs have shape (points, channels). The first stores float32 values,
    the second a vec3f per channel. Padding and interpolation follow
    sample_features. Linear derivatives at lattice knots use the cell starting
    there. Bezier uses the upper-centered stencil at half integers. Nearest
    returns zero spatial derivatives. With fixed stencil choices, Warp Tape
    differentiates losses on either output into both input positions and features.
    """
    return _transfer(source, points, features, mode, spatial=True)


def deposit_features(target, points: wp.array, features: wp.array, *, mode: str = "linear") -> wp.array:
    """Sum (points, channels) float32 features into the grid with sample_features' transpose.

    For a Grid, missing voxels discard their contribution. For an IndexMap,
    aliased and background contributions accumulate into the same external rows
    used for sampling. Nearest sends each point to its selected row. Weights, coordinate units and position
    derivatives follow sample_features. The result starts at zero on every call.
    """
    return _transfer(target, points, features, mode, deposit=True)
