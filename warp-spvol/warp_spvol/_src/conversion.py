# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Convert resident scalar payloads between value blocks and external feature rows."""

import warp as wp

from ._array import _check_strides
from .field import IndexMap, ValueField, index_map, read_value, row_from_rank, value_field
from .grid import Grid, rank_from_address, slot_coord
from .topology import prune_topology


@wp.kernel
def _expand(view: IndexMap, features: wp.array[float], blocks: wp.array[float]):
    slot = wp.tid()
    blocks[slot] = features[row_from_rank(view, rank_from_address(view.grid, slot))]


def index_to_value(view: IndexMap, features: wp.array) -> ValueField:
    """Materialize external float32 rows in dense leaf blocks on the same topology.

    Every active voxel gets its mapped value, including active aliases of the
    background row. The exterior is a scalar snapshot of that row. A single
    scalar is read back to set it. Tape differentiates the block payload back
    to its source rows. To learn a background from missing-voxel queries, sample
    the IndexMap directly with sample_indexed.
    """
    device = view.grid.leaf_coords.device
    if (
        not isinstance(features, wp.array)
        or features.ndim != 1
        or features.dtype != wp.float32
        or features.device != device
        or len(features) < view.feature_count
    ):
        raise ValueError("expected float32 rows covering the index map on the grid device")
    _check_strides(features.shape, features.dtype, features.strides)
    background = float(features[view.background_row : view.background_row + 1].numpy()[0])
    blocks = wp.empty(512 * len(view.grid.leaf_coords), float, device=device, requires_grad=features.requires_grad)
    if len(blocks):
        wp.launch(_expand, len(blocks), [view, features], [blocks], device=device)
    return value_field(view.grid, blocks, background)


@wp.kernel(enable_backward=False)
def _in_range(field: ValueField, lo: wp.float64, hi: wp.float64, keep: wp.array[bool]):
    slot = wp.tid()
    rank = rank_from_address(field.grid, slot)
    if rank >= 0:
        value = wp.float64(field.values[slot])
        keep[rank] = lo < value and value < hi


@wp.kernel
def _pack(field: ValueField, grid: Grid, shared_grid: bool, background: float, rows: wp.array[float]):
    slot = wp.tid()
    if slot == grid.leaf_coords.shape[0] * 512:
        rows[grid.active_count] = background
    else:
        rank = rank_from_address(grid, slot)
        if rank >= 0:
            if shared_grid:
                rows[rank] = field.values[slot]
            else:
                rows[rank] = read_value(field, slot_coord(grid.leaf_coords[slot >> 9], slot))


def value_to_index(
    field: ValueField, *, value_range: tuple[float, float] | None = None, background: float | None = None
) -> tuple[IndexMap, wp.array]:
    """Pack active samples in rank order and append one external background row.

    By default the result shares the field's topology. An open value_range
    selects active samples strictly between its two endpoints, omitting empty
    leaves and retaining the relative order of surviving samples. For a
    truncated level set use (-width, width) to extract the unsaturated band.
    Membership is discrete. Tape differentiates the selected values.

    An index map has one background row. A field with spatially varying background signs
    requires an explicit background for unselected and missing voxels. The
    original value field retains the spatial signs needed for solid operations.
    """
    if background is None:
        if len(field.tile_signs) or (field._negative_slots is not None and len(field._negative_slots)):
            raise ValueError("choose a single background value for an index map of a signed field")
        background = field.background
    grid, device = field.grid, field.values.device
    if value_range is not None:
        lower, upper = map(float, value_range)
        if not lower < upper:
            raise ValueError("value_range must have two increasing endpoints")
        keep = wp.empty(grid.active_count, bool, device=device)
        if len(field.values):
            wp.launch(_in_range, len(field.values), [field, lower, upper, keep], device=device, record_tape=False)
        grid = prune_topology(grid, keep)
    view = index_map(grid, grid.active_count)
    rows = wp.empty(view.feature_count, float, device=device, requires_grad=field.values.requires_grad)
    wp.launch(
        _pack,
        512 * len(grid.leaf_coords) + 1,
        [field, grid, value_range is None, float(background)],
        [rows],
        device=device,
    )
    return view, rows
