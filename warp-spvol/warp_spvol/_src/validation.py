# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Opt-in integrity checks for the arrays that make up a resident grid."""

import warp as wp

from ._array import _check_strides
from .grid import Grid, _directory_summary, _find, _slot_count


@wp.kernel(enable_backward=False)
def _count_owners(entries: wp.array[int], owned: wp.array[int], bit: int, errors: wp.array[int]):
    entry = entries[wp.tid()]
    if entry != 0:
        # Entries are one-based. Never dereference one until its range is known.
        if entry < 1 or entry > owned.shape[0]:
            wp.atomic_or(errors, 0, bit)
        elif wp.atomic_exch(owned, entry - 1, 1) != 0:
            wp.atomic_or(errors, 0, bit)


@wp.kernel(enable_backward=False)
def _missing_owner(owned: wp.array[int], bit: int, errors: wp.array[int]):
    if owned[wp.tid()] == 0:
        wp.atomic_or(errors, 0, bit)


@wp.kernel(enable_backward=False)
def _rank_prefix(masks: wp.array[wp.uint32], bases: wp.array[int], count: int, errors: wp.array[int]):
    i = wp.tid()
    end = bases[i + 1]
    if (
        (i == 0 and bases[i] != 0)
        or wp.int64(bases[i]) + wp.int64(wp.bit_count(masks[i])) != wp.int64(end)
        or (i + 1 == masks.shape[0] and end != count)
    ):
        wp.atomic_or(errors, 0, 8)


@wp.kernel(enable_backward=False)
def _check_keys(keys: wp.array[wp.vec3i], buckets: wp.array[int], limit: int, summary: wp.array[int]):
    i = wp.tid()
    p = keys[i]
    if wp.min(p) < -limit or wp.max(p) >= limit or _find(keys, buckets, p) != i:
        wp.atomic_or(summary, 0, 4)


def validate_grid(grid: Grid) -> None:
    """Raise ValueError when resident topology, addressing or cached bounds are inconsistent.

    Checks both directories, the masks and exclusive sample ranks, and complete
    coordinate-to-leaf lookup. Every stored nonzero child or bucket entry must
    name a unique existing row. All IDs and the existence of a terminating hash
    bucket are verified before traversal. Keep the input arrays unchanged until validation returns.

    This opt-in operation synchronizes the grid device and uses temporary device
    storage proportional to the number of directory keys, lower nodes and leaves.
    Call it between updates on valid Warp array allocations.
    """
    if not isinstance(grid, Grid.instance_type):
        raise TypeError("expected a Grid")
    d = grid.directory
    coords = grid.leaf_coords
    arrays = (
        ("leaf coordinates", coords, wp.vec3i),
        ("directory keys", d.keys, wp.vec3i),
        ("directory buckets", d.buckets, wp.int32),
        ("upper children", d.upper_children, wp.int32),
        ("lower children", d.lower_children, wp.int32),
        ("activity masks", grid.masks, wp.uint32),
        ("rank bases", grid.bases, wp.int32),
    )
    for name, array, dtype in arrays:
        if not isinstance(array, wp.array) or array.ndim != 1 or array.dtype != dtype:
            raise ValueError(f"invalid array for {name}")
        if array.device != coords.device or len(array) > 2**31 - 1 or (len(array) and not array.ptr):
            raise ValueError(f"invalid device or addressing for {name}")
        _check_strides(array.shape, dtype, array.strides)

    device = coords.device
    slots = _slot_count(coords)
    if d.tree not in (0, 1):
        raise ValueError("unknown leaf directory layout")
    keys, capacity = len(d.keys), len(d.buckets)
    if capacity <= keys or capacity & (capacity - 1):
        raise ValueError("hash buckets require a power-of-two capacity and an empty slot")
    lower = len(d.lower_children) // 4096
    if d.tree:
        if len(d.upper_children) != keys * 32768 or len(d.lower_children) != lower * 4096:
            raise ValueError("invalid upper or lower child table shape")
    elif keys != len(coords) or len(d.upper_children) or len(d.lower_children):
        raise ValueError("leaf hash requires one key per leaf and empty child tables")

    words = len(grid.masks)
    if words:
        if words != slots // 32 or len(grid.bases) != words + 1 or not 0 <= grid.active_count <= slots:
            raise ValueError("invalid mask, rank base or active count shape")
    elif len(grid.bases) or grid.active_count != slots:
        raise ValueError("dense ranks require the full slot count and empty rank bases")

    errors = wp.zeros(1, int, device=device)
    tables = [(d.buckets, keys, 1)]
    if d.tree:
        tables.extend(((d.upper_children, lower, 2), (d.lower_children, len(coords), 4)))
    for entries, n, bit in tables:
        owned = wp.zeros(n, int, device=device)
        if len(entries):
            wp.launch(_count_owners, len(entries), [entries, owned, bit, errors], device=device, record_tape=False)
        if n:
            wp.launch(_missing_owner, n, [owned, bit, errors], device=device, record_tape=False)
    if words:
        wp.launch(
            _rank_prefix, words, [grid.masks, grid.bases, grid.active_count, errors], device=device, record_tape=False
        )
    status = int(errors.numpy()[0])
    for bit, name in ((1, "bucket"), (2, "upper child"), (4, "lower child"), (8, "rank prefix")):
        if status & bit:
            raise ValueError(f"invalid {name} entries")

    # Unique bucket ownership plus capacity > keys proves lookup terminates, even for a missing key.
    summary = _directory_summary(coords, d)
    if keys:
        wp.launch(
            _check_keys,
            keys,
            [d.keys, d.buckets, 2**19 if d.tree else 2**28, summary],
            device=device,
            record_tape=False,
        )
    info = summary.numpy()
    if info[0] & 1:
        raise ValueError("leaf coordinates exceed the signed voxel lattice")
    if info[0] & 2:
        raise ValueError("a leaf coordinate does not resolve to its own row")
    if info[0] & 4:
        raise ValueError("a directory key is out of range or unreachable in its hash table")
    lo, hi = (tuple(info[1:4]), tuple(info[4:7])) if len(coords) else ((0, 0, 0), (-1, -1, -1))
    if tuple(d.leaf_min) != lo or tuple(d.leaf_max) != hi:
        raise ValueError("cached leaf bounds differ from allocated leaf coordinates")
