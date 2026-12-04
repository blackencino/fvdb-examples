# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Grouped dyadic max pooling and overlapping window reductions."""

import math
from typing import Any

import warp as wp

from ._array import _box_coord
from .field import IndexMap, row_from_rank
from .grid import Grid, _shr, voxel_index
from .topology import active_voxels


@wp.kernel(enable_backward=False)
def _group(points: wp.array[wp.vec3i], grid: Grid, bits: int, first: wp.array[int], following: wp.array[int]):
    i = wp.tid()
    parent = voxel_index(grid, _shr(points[i], bits))
    if parent >= 0:
        following[i] = wp.atomic_exch(first, parent, i)


@wp.func
def _scalar(values: wp.array[float], row: int, channel: int):
    return values[row]


@wp.func
def _channel(values: wp.array2d[float], row: int, channel: int):
    return values[row, channel]


@wp.func
def _precedes(p: wp.vec3i, q: wp.vec3i):
    return p[0] < q[0] or (p[0] == q[0] and (p[1] < q[1] or (p[1] == q[1] and p[2] < q[2])))


def _make_select(read):
    @wp.kernel(enable_backward=False)
    def select(
        source: IndexMap,
        values: Any,
        points: wp.array[wp.vec3i],
        first: wp.array[int],
        following: wp.array[int],
        rows: wp.array2d[int],
    ):
        i, c = wp.tid()
        maximum = float(-wp.inf)
        winner = int(-1)
        rank = first[i]
        while rank >= 0:
            value = read(values, row_from_rank(source, rank), c)
            if value > maximum or (winner >= 0 and value == maximum and _precedes(points[rank], points[winner])):
                maximum = value
                winner = rank
            rank = following[rank]
        row = int(-1)
        if winner >= 0:
            row = row_from_rank(source, winner)
        rows[i, c] = row

    return select


_select_scalar = _make_select(_scalar)
_select_channels = _make_select(_channel)


@wp.kernel
def _gather_scalar(values: wp.array[float], rows: wp.array2d[int], out: wp.array[float]):
    i = wp.tid()
    row = rows[i, 0]
    value = float(-wp.inf)
    if row >= 0:
        value = values[row]
    out[i] = value


@wp.kernel
def _gather_channels(values: wp.array2d[float], rows: wp.array2d[int], out: wp.array2d[float]):
    i, c = wp.tid()
    row = rows[i, c]
    value = float(-wp.inf)
    if row >= 0:
        value = values[row, c]
    out[i, c] = value


def _gather_winners(channels, rows, output):
    scalar = channels.ndim == 1
    wp.launch(
        _gather_scalar if scalar else _gather_channels,
        rows.shape[0] if scalar else rows.shape,
        [channels, rows, output],
        device=channels.device,
    )


def _pool_arrays(values, coarse):
    out = wp.empty(
        (coarse.active_count, *values.shape[1:]), values.dtype, device=values.device, requires_grad=values.requires_grad
    )
    channels = values.view(wp.float32) if values.dtype != wp.float32 else values
    output = out.view(wp.float32) if out.dtype != wp.float32 else out
    return out, channels, output


def _make_scatter(read):
    @wp.kernel(module="unique")
    def scatter(
        source: IndexMap,
        points: wp.array[wp.vec3i],
        values: Any,
        coarse: Grid,
        bits: int,
        totals: wp.array2d[wp.float64],
    ):
        i = wp.tid()
        parent = voxel_index(coarse, _shr(points[i], bits))
        if parent >= 0:
            row = row_from_rank(source, i)
            for c in range(totals.shape[1]):
                wp.atomic_add(totals, parent, c, wp.float64(read(values, row, c)))

    return scatter


_scatter_scalar = _make_scatter(_scalar)
_scatter_channels = _make_scatter(_channel)


@wp.kernel
def _divide(totals: wp.array2d[wp.float64], weight: wp.float64, values: wp.array2d[float]):
    i, c = wp.tid()
    values[i, c] = float(totals[i, c] * weight)


def mean_pool(source, values, coarse, bits):
    if values.ndim == 2 and coarse.active_count > 1 and values.shape[1] >= 2**28:
        # A double-precision row stride would overflow Warp's int32 stride descriptor.
        extent = (1 << bits,) * 3
        return window_pool(source, values, coarse, extent, extent, "mean")
    out, channels, output = _pool_arrays(values, coarse)
    if not out.size:
        return out
    flat = output.reshape((len(out), 1)) if output.ndim == 1 else output
    totals = wp.zeros(flat.shape, wp.float64, device=values.device, requires_grad=values.requires_grad)
    if source.grid.active_count:
        points = active_voxels(source.grid)
        wp.launch(
            _scatter_scalar if channels.ndim == 1 else _scatter_channels,
            len(points),
            [source, points, channels, coarse, bits, totals],
            device=values.device,
        )
    wp.launch(_divide, flat.shape, [totals, wp.float64(1.0 / (1 << (3 * bits))), flat], device=values.device)
    return out


def max_pool(source, values, coarse, bits):
    device = values.device
    out, channels, output = _pool_arrays(values, coarse)
    if not out.size:
        return out

    points = active_voxels(source.grid)
    first = wp.full(coarse.active_count, -1, dtype=int, device=device)
    following = wp.empty(len(points), dtype=int, device=device)
    if len(points):
        wp.launch(_group, len(points), [points, coarse, bits, first, following], device=device, record_tape=False)
    dim = (coarse.active_count, channels.shape[1] if channels.ndim == 2 else 1)
    rows = wp.empty(dim, int, device=device)
    scalar = channels.ndim == 1
    wp.launch(
        _select_scalar if scalar else _select_channels,
        dim,
        [source, channels, points, first, following],
        [rows],
        device=device,
        record_tape=False,
    )
    _gather_winners(channels, rows, output)
    return out


def _make_window(read, maximum):
    @wp.kernel(module="unique", enable_backward=not maximum)
    def window(
        source: IndexMap,
        values: Any,
        points: wp.array[wp.vec3i],
        targets: wp.array[wp.vec3i],
        extent: wp.vec3i,
        stride: wp.vec3i,
        count: int,
        scan_source: bool,
        scale: wp.float64,
        rows: wp.array2d[int],
        output: wp.array2d[float],
    ):
        i, c = wp.tid()
        lo = wp.cw_mul(wp.vec3l(targets[i]), wp.vec3l(stride))
        hi = lo + wp.vec3l(extent) - wp.vec3l(wp.int64(1))
        total = wp.float64(0.0)
        best = float(-wp.inf)
        winner = int(-1)
        first = wp.vec3i(0)
        for k in range(count):
            rank = int(-1)
            p = wp.vec3i(0)
            if scan_source:
                p = points[k]
                q = wp.vec3l(p)
                if wp.min(q - lo) >= wp.int64(0) and wp.min(hi - q) >= wp.int64(0):
                    rank = k
            else:
                q = lo + wp.vec3l(_box_coord(wp.vec3i(0), extent, k))
                if wp.min(q) >= wp.int64(-2147483648) and wp.max(q) <= wp.int64(2147483647):
                    p = wp.vec3i(q)
                    rank = voxel_index(source.grid, p)
            if rank >= 0:
                row = row_from_rank(source, rank)
                v = read(values, row, c)
                if wp.static(maximum):
                    if v > best or (winner >= 0 and v == best and _precedes(p, first)):
                        best = v
                        winner = row
                        first = p
                else:
                    total += wp.float64(v)
        if wp.static(maximum):
            rows[i, c] = winner
        else:
            output[i, c] = float(total * scale)

    return window


_windows = {
    (scalar, maximum): _make_window(_scalar if scalar else _channel, maximum)
    for scalar in (False, True)
    for maximum in (False, True)
}


def window_pool(source, values, coarse, extent, stride, reduction):
    device = values.device
    out, channels, output = _pool_arrays(values, coarse)
    if not out.size:
        return out
    volume = math.prod(extent)
    scan = source.grid.active_count < volume
    points = active_voxels(source.grid) if scan else wp.empty(0, wp.vec3i, device=device)
    targets = active_voxels(coarse)
    maximum = reduction == "max"
    flat = output.reshape((len(out), 1)) if output.ndim == 1 else output
    rows = wp.empty(flat.shape if maximum else (0, 0), int, device=device)
    args = [
        source,
        channels,
        points,
        targets,
        wp.vec3i(*extent),
        wp.vec3i(*stride),
        min(volume, source.grid.active_count),
        scan,
        wp.float64(1.0 / volume),
        rows,
        flat,
    ]
    wp.launch(_windows[channels.ndim == 1, maximum], flat.shape, args, device=device, record_tape=not maximum)
    if maximum:
        _gather_winners(channels, rows, output)
    return out
