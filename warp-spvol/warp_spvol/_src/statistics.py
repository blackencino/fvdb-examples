# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Grid and node statistics of active scalar samples in voxel index space."""

import warp as wp
from warp.utils import array_scan, radix_sort_pairs

from ._array import _scan_total
from .field import ValueField
from .grid import _find, _project, _unique_keys, rank_from_address, slot_coord


@wp.struct
class FieldStatistics:
    """Active sample count, inclusive voxel bounds, extrema and population moments."""

    count: int
    bbox_min: wp.vec3i
    bbox_max: wp.vec3i
    minimum: float
    maximum: float
    mean: wp.float64
    variance: wp.float64


@wp.func
def _merge(a: FieldStatistics, b: FieldStatistics):
    if a.count == 0:
        return b
    if b.count == 0:
        return a

    result = FieldStatistics()
    result.count = a.count + b.count
    result.bbox_min = wp.min(a.bbox_min, b.bbox_min)
    result.bbox_max = wp.max(a.bbox_max, b.bbox_max)
    # Pick the first slot at a tie and propagate NaNs across both extrema.
    result.minimum = a.minimum if a.minimum <= b.minimum or wp.isnan(a.minimum) else b.minimum
    result.maximum = a.maximum if a.maximum >= b.maximum or wp.isnan(a.maximum) else b.maximum
    # Combine centered moments without subtracting two nearly equal raw moments.
    wa = wp.float64(a.count) / wp.float64(result.count)
    wb = wp.float64(b.count) / wp.float64(result.count)
    delta = b.mean - a.mean
    result.mean = a.mean + wb * delta
    result.variance = wa * a.variance + wb * b.variance + wa * wb * delta * delta
    return result


@wp.func
def _empty_stats(background: float):
    stats = FieldStatistics()
    stats.bbox_max = wp.vec3i(-1)
    stats.minimum = background
    stats.maximum = background
    return stats


@wp.kernel
def _summarize(field: ValueField, out: wp.array[FieldStatistics]):
    group = wp.tid()
    total = _empty_stats(field.background)
    for k in range(wp.static(16)):
        slot = group * 16 + k
        if rank_from_address(field.grid, slot) >= 0:
            p = slot_coord(field.grid.leaf_coords[slot >> 9], slot)
            value = field.values[slot]
            sample = FieldStatistics()
            sample.count = 1
            sample.bbox_min = p
            sample.bbox_max = p
            sample.minimum = value
            sample.maximum = value
            sample.mean = wp.float64(value)
            if not wp.isfinite(value):
                sample.mean = wp.float64(wp.nan)
                sample.variance = wp.float64(wp.nan)
            total = _merge(total, sample)
    out[group] = total


@wp.kernel
def _reduce(partial: wp.array[FieldStatistics], out: wp.array[FieldStatistics]):
    group = wp.tid()
    total = FieldStatistics()
    for k in range(wp.static(16)):
        i = group * 16 + k
        if i < partial.shape[0]:
            total = _merge(total, partial[i])
    out[group] = total


@wp.kernel
def _reduce_pairs(partial: wp.array[FieldStatistics], out: wp.array[FieldStatistics]):
    i = wp.tid()
    out[i] = _merge(partial[2 * i], partial[2 * i + 1])


@wp.kernel
def _empty(background: float, out: wp.array[FieldStatistics]):
    out[wp.tid()] = _empty_stats(background)


def field_statistics(field: ValueField, *, per_leaf: bool = False) -> wp.array:
    """Return global statistics or one record per allocated leaf on the field device.

    By default the array has one element. With `per_leaf=True`, the record at
    index i describes `field.grid.leaf_coords[i]`, including allocated leaves
    with no active samples. A grid without leaves returns a zero-length array.

    Only active values contribute. Missing leaves, inactive slots and signed
    background tiles have zero weight. The bounds enclose active voxel centers
    in integer index space. An empty record has bounds (0,0,0) to (-1,-1,-1),
    exterior background extrema and zero moments.

    The mean and population variance use float64. Standard deviation is the
    square root of variance. Any nonfinite active value gives NaN moments;
    NaN propagates through extrema. Tape differentiates finite values on fixed
    topology and chooses the first active storage slot at an extremum tie.
    """
    device = field.values.device
    grad = field.values.requires_grad
    count = len(field.grid.leaf_coords) if per_leaf else 1
    if not field.grid.active_count:
        out = wp.empty(count, FieldStatistics, device=device, requires_grad=grad)
        if count:
            wp.launch(_empty, count, [field.background], [out], device=device)
        return out
    groups = len(field.values) // 16
    partial = wp.empty(groups, FieldStatistics, device=device, requires_grad=grad)
    wp.launch(_summarize, groups, [field], [partial], device=device)
    while len(partial) > count:
        # 512 samples yield 32 partials per leaf and then two. Finish those
        # pairs directly to preserve each leaf's own bounds and moments.
        pairs = per_leaf and len(partial) == 2 * count
        groups = count if pairs else (len(partial) + 15) // 16
        out = wp.empty(groups, FieldStatistics, device=device, requires_grad=grad)
        wp.launch(_reduce_pairs if pairs else _reduce, groups, [partial], [out], device=device)
        partial = out
    return partial


@wp.kernel(enable_backward=False)
def _group_leaves(
    projected: wp.array[wp.vec3i],
    nodes: wp.array[wp.vec3i],
    buckets: wp.array[int],
    groups: wp.array[int],
    order: wp.array[int],
    counts: wp.array[int],
):
    i = wp.tid()
    node = _find(nodes, buckets, projected[i])
    groups[i] = node
    order[i] = i
    wp.atomic_add(counts, node, 1)


@wp.kernel(enable_backward=False)
def _chunk_counts(offsets: wp.array[int], counts: wp.array[int]):
    node = wp.tid()
    counts[node] = (offsets[node + 1] - offsets[node] + 15) // 16


@wp.kernel
def _reduce_nodes(
    partial: wp.array[FieldStatistics],
    order: wp.array[int],
    offsets: wp.array[int],
    next_offsets: wp.array[int],
    out: wp.array[FieldStatistics],
):
    i = wp.tid()
    node = wp.lower_bound(next_offsets, i + 1) - 1
    start = offsets[node] + 16 * (i - next_offsets[node])
    total = FieldStatistics()
    for k in range(wp.static(16)):
        j = start + k
        if j < offsets[node + 1]:
            if order.shape[0]:
                j = order[j]
            total = _merge(total, partial[j])
    out[i] = total


def node_statistics(field: ValueField, level: str) -> tuple[wp.array, wp.array]:
    """Return aligned parent coordinates and their active-sample statistics on the field device.

    A lower node covers 128³ voxels and an upper node covers 4096³. Coordinates
    are in node units. Multiply by the width to get the inclusive voxel origin.
    Every parent of an allocated leaf appears once, even when its active count
    is zero. Each record describes the coordinate at the same array index.
    Node order is unspecified. Both grid layouts use the same aligned regions.

    Counts, inclusive voxel bounds, extrema, population moments and empty
    records follow field_statistics. Missing signed tiles have zero weight.
    Stable grouping makes an extrema tie choose its first active leaf-storage
    slot, matching field_statistics. Tape differentiates finite values on
    fixed topology. The reduction uses temporary storage proportional to the
    allocated leaf and node counts in addition to the per-leaf reduction.
    """
    if level not in ("lower", "upper"):
        raise ValueError("level must be 'lower' or 'upper'")
    grid = field.grid
    leaves = grid.leaf_coords
    device = leaves.device
    partial = field_statistics(field, per_leaf=True)
    if not len(leaves):
        return leaves, partial
    projected = wp.empty_like(leaves)
    wp.launch(
        _project, len(leaves), [leaves, 4 if level == "lower" else 9, projected], device=device, record_tape=False
    )
    if level == "upper" and grid.directory.tree:
        # The returned coordinate array can be edited independently of the resident directory.
        nodes, buckets = wp.clone(grid.directory.keys), grid.directory.buckets
    else:
        nodes, buckets = _unique_keys(projected)
    groups = wp.empty(2 * len(leaves), int, device=device)
    order = wp.empty_like(groups)
    counts = wp.zeros(len(nodes) + 1, int, device=device)
    wp.launch(
        _group_leaves, len(leaves), [projected, nodes, buckets, groups, order, counts], device=device, record_tape=False
    )
    radix_sort_pairs(groups, order, len(leaves))
    offsets = wp.empty_like(counts)
    array_scan(counts, offsets, inclusive=False)
    while True:
        counts = wp.zeros_like(offsets)
        wp.launch(_chunk_counts, len(nodes), [offsets, counts], device=device, record_tape=False)
        next_offsets, size = _scan_total(counts)
        out = wp.empty(size, FieldStatistics, device=device, requires_grad=field.values.requires_grad)
        wp.launch(_reduce_nodes, size, [partial, order, offsets, next_offsets, out], device=device)
        if size == len(nodes):
            return nodes, out
        partial, offsets = out, next_offsets
        order = wp.empty(0, int, device=device)
