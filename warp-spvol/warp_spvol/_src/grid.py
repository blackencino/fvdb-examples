# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Composable single-grid topology in Warp arrays. Coordinates are in an integer lattice.

A leaf coordinate counts 8-voxel blocks. The 512 slots of each leaf are
z-contiguous. Roots, upper tables, lower tables, bit masks and compact ranks have
independent arrays. The caller owns the value arrays or external feature tensors.
"""

import math
from typing import Any

import warp as wp

from ._array import _box_coord, _check_strides, _check_voxel_coords, _scan_total

_OUTSIDE_LATTICE = wp.constant(-2)


@wp.struct
class LeafDirectory:
    """Device-resident lookup tables mapping voxel coordinates to 8³ leaf IDs.

    leaf_min and leaf_max bound all allocated leaves, inclusive, in leaf coordinates.
    An empty directory has leaf_min=(0, 0, 0) and leaf_max=(-1, -1, -1).
    """

    tree: wp.int32
    leaf_min: wp.vec3i
    leaf_max: wp.vec3i
    keys: wp.array[wp.vec3i]
    buckets: wp.array[wp.int32]
    upper_children: wp.array[wp.int32]
    lower_children: wp.array[wp.int32]


@wp.struct
class Grid:
    """Sparse topology with read-only construction order, masks, ranks and leaf directory."""

    leaf_coords: wp.array[wp.vec3i]
    directory: LeafDirectory
    masks: wp.array[wp.uint32]
    bases: wp.array[wp.int32]
    active_count: wp.int32


@wp.func
def _round_voxel_component(x: wp.float64):
    # Exact ties round toward +infinity. Forming x + 0.5 loses predecessors
    # of half integers and can round representable odd integer inputs upward.
    lower = wp.floor(x)
    return lower + wp.float64(x - lower >= wp.float64(0.5))


@wp.func
def slot_coord(leaf: wp.vec3i, i: int):
    return leaf * 8 + wp.vec3i((i >> 6) & 7, (i >> 3) & 7, i & 7)


@wp.func
def _shr(p: wp.vec3i, bits: int):
    return wp.vec3i(p[0] >> bits, p[1] >> bits, p[2] >> bits)


@wp.func
def _local(p: wp.vec3i, bits: int):
    mask = (1 << bits) - 1
    return (((p[0] & mask) << bits | (p[1] & mask)) << bits) | (p[2] & mask)


@wp.func
def _bucket(key: wp.vec3i, mask: int):
    # Odd multipliers mix neighboring triples; avalanche the common high bits.
    h = wp.uint32(key[0]) * wp.uint32(73856093)
    h = h ^ (wp.uint32(key[1]) * wp.uint32(19349663))
    h = h ^ (wp.uint32(key[2]) * wp.uint32(83492791))
    h = (h ^ (h >> wp.uint32(16))) * wp.uint32(0x7FEB352D)
    h = h ^ (h >> wp.uint32(15))
    return int(h & wp.uint32(mask))


@wp.func
def _find(keys: wp.array[wp.vec3i], buckets: wp.array[int], key: wp.vec3i):
    mask = buckets.shape[0] - 1
    pos = _bucket(key, mask)
    result = int(-1)
    while True:
        entry = buckets[pos]
        if entry == 0:
            break
        if keys[entry - 1] == key:
            result = entry - 1
            break
        pos = (pos + 1) & mask
    return result


@wp.func
def _probe_leaf(grid: LeafDirectory, p: wp.vec3i):
    """Return the leaf ID or the width of the aligned missing cube in voxels."""
    leaf = int(-1)
    if grid.tree != 0:
        root_key = _shr(p, 12)
        upper = int(-1)
        if grid.keys.shape[0] == 1:
            if root_key == grid.keys[0]:
                upper = 0
        else:
            upper = _find(grid.keys, grid.buckets, root_key)
        if upper < 0:
            return wp.vec2i(-1, 4096)
        lower = grid.upper_children[(upper << 15) + _local(_shr(p, 7), 5)] - 1
        if lower < 0:
            return wp.vec2i(-1, 128)
        leaf = grid.lower_children[(lower << 12) + _local(_shr(p, 3), 4)] - 1
    else:
        leaf = _find(grid.keys, grid.buckets, _shr(p, 3))
    if leaf < 0:
        return wp.vec2i(-1, 8)
    return wp.vec2i(leaf, 1)


@wp.func
def find_leaf(directory: LeafDirectory, p: wp.vec3i) -> int:
    """Return the leaf ID for integer voxel coordinates, or -1 for a missing leaf."""
    return _probe_leaf(directory, p)[0]


@wp.func
def probe_extent(grid: Grid, p: wp.vec3i) -> wp.vec2i:
    """Return the dense leaf address and width of the aligned region in voxels.

    A present leaf returns a slot and width 1, including inactive slots.
    A missing region returns -1 and width 8, 128 or 4096.
    """
    hit = _probe_leaf(grid.directory, p)
    if hit[0] < 0:
        return hit
    return wp.vec2i((hit[0] << 9) + _local(p, 3), 1)


@wp.func
def voxel_address(grid: Grid, p: wp.vec3i) -> int:
    """Return the dense z-contiguous slot in an allocated leaf, or -1."""
    return probe_extent(grid, p)[0]


@wp.func
def _corner_address(grid: Grid, base: wp.vec3i, slot: int, offset: wp.vec3i):
    q = base + offset
    if ((base[0] ^ q[0]) | (base[1] ^ q[1]) | (base[2] ^ q[2])) & ~7 == 0:
        if slot < 0:
            return -1
        return slot + offset[0] * 64 + offset[1] * 8 + offset[2]
    # A signed-lattice neighbor past the last voxel has no address.
    for axis in range(wp.static(3)):
        if ((base[axis] ^ q[axis]) & (offset[axis] ^ q[axis])) < 0:
            return _OUTSIDE_LATTICE
    return voxel_address(grid, q)


@wp.func
def rank_from_address(grid: Grid, addr: int) -> int:
    """Return the compact active rank, or -1 if the slot is inactive or outside this grid."""
    # Include negative sentinels and a past-the-end slot in a single unsigned comparison.
    if wp.uint32(addr) >= wp.uint32(grid.leaf_coords.shape[0] << 9):
        return -1
    if grid.masks.shape[0] == 0:
        return addr
    word = addr >> 5
    bit = wp.uint32(1) << wp.uint32(addr & 31)
    mask = grid.masks[word]
    if (mask & bit) == wp.uint32(0):
        return -1
    return grid.bases[word] + wp.bit_count(mask & (bit - wp.uint32(1)))


@wp.func
def voxel_index(grid: Grid, p: wp.vec3i) -> int:
    """Return the zero-based active rank or -1 at an inactive or missing voxel."""
    return rank_from_address(grid, voxel_address(grid, p))


@wp.func
def address_from_rank(grid: Grid, rank: int) -> int:
    """Return the leaf slot of an active rank, or -1 for an invalid rank.

    Together with slot_coord this inverts voxel_index without a separate
    inverse table. For a full sequential pass use active_voxels or active_addresses.
    """
    if wp.uint32(rank) >= wp.uint32(grid.active_count):
        return -1
    if grid.masks.shape[0] == 0:
        return rank
    # bases includes the final count. Repeated offsets belong to empty words.
    word = wp.lower_bound(grid.bases, rank + 1) - 1
    local = rank - grid.bases[word]
    mask = grid.masks[word]
    bit = int(0)
    for k in range(wp.static(5)):
        width = 16 >> k
        count = wp.bit_count(mask & ((wp.uint32(1) << wp.uint32(width)) - wp.uint32(1)))
        if local >= count:
            local -= count
            bit += width
            mask = mask >> wp.uint32(width)
    return (word << 5) + bit


@wp.kernel
def _pack(flags: wp.array[Any], masks: wp.array[wp.uint32], counts: wp.array[int]):
    word = wp.tid()
    mask = wp.uint32(0)
    for b in range(32):
        if bool(flags[(word << 5) + b]):
            mask = mask | (wp.uint32(1) << wp.uint32(b))
    masks[word] = mask
    counts[word] = wp.bit_count(mask)


@wp.kernel
def _project(coords: wp.array[wp.vec3i], bits: int, parent_keys: wp.array[wp.vec3i]):
    i = wp.tid()
    parent_keys[i] = _shr(coords[i], bits)


@wp.kernel
def _insert(keys: wp.array[wp.vec3i], buckets: wp.array[int]):
    # Publish only an integer pointing at immutable, pre-written coordinates:
    # collisions can compare keys safely without a second write or a spin lock.
    i = wp.tid()
    key = keys[i]
    mask = buckets.shape[0] - 1
    pos = _bucket(key, mask)
    while True:
        previous = wp.atomic_cas(buckets, pos, 0, i + 1)
        if previous == 0:
            break
        if keys[previous - 1] == key:
            break
        pos = (pos + 1) & mask


@wp.kernel
def _occupied(buckets: wp.array[int], counts: wp.array[int]):
    i = wp.tid()
    counts[i] = int(buckets[i] != 0)


@wp.kernel
def _compact(
    source_keys: wp.array[wp.vec3i],
    buckets: wp.array[int],
    offsets: wp.array[int],
    compact_keys: wp.array[wp.vec3i],
):
    i = wp.tid()
    entry = buckets[i]
    if entry:
        new_id = offsets[i]
        compact_keys[new_id] = source_keys[entry - 1]
        buckets[i] = new_id + 1


@wp.kernel
def _wire(
    child: wp.array[wp.vec3i],
    parent: wp.array[wp.vec3i],
    buckets: wp.array[int],
    bits: int,
    children: wp.array[int],
):
    i = wp.tid()
    c = child[i]
    owner = _find(parent, buckets, _shr(c, bits))
    wp.atomic_exch(children, (owner << (3 * bits)) + _local(c, bits), i + 1)


def _capacity(count):
    return 1 << (max(2, 2 * count) - 1).bit_length()


def _table(keys):
    capacity = _capacity(len(keys))
    if capacity > 2**30:
        raise ValueError("Hash table exceeds signed 32-bit addressing")
    buckets = wp.zeros(capacity, dtype=int, device=keys.device)
    if len(keys):
        wp.launch(_insert, len(keys), [keys, buckets], device=keys.device)
    return buckets


def _unique_keys(keys):
    buckets = _table(keys)
    if len(keys) <= 1:
        return keys, buckets
    counts = wp.zeros(len(buckets) + 1, dtype=int, device=keys.device)
    wp.launch(_occupied, len(buckets), [buckets, counts], device=keys.device)
    offsets, n = _scan_total(counts)
    unique = wp.empty(n, dtype=wp.vec3i, device=keys.device)
    if n:
        wp.launch(_compact, len(buckets), [keys, buckets, offsets, unique], device=keys.device)
    return unique, buckets


def _combine_coords(a, b):
    if not len(a):
        return b
    if not len(b):
        return a
    combined = wp.empty(len(a) + len(b), wp.vec3i, device=a.device)
    wp.copy(combined, a)
    wp.copy(combined, b, dest_offset=len(a))
    return _unique_keys(combined)[0]


def _parents(child, bits):
    device = child.device
    projected = wp.empty_like(child)
    if len(child):
        wp.launch(_project, len(child), [child, bits, projected], device=device)
    parents, buckets = _unique_keys(projected)
    n = len(parents)
    table_size = n << (3 * bits)
    if table_size > 2**31 - 1:
        raise ValueError("Dense child tables exceed signed 32-bit addressing")
    children = wp.zeros(table_size, dtype=int, device=device)
    if len(child):
        wp.launch(_wire, len(child), [child, parents, buckets, bits, children], device=device)
    return parents, buckets, children


@wp.kernel
def _activate_points(
    points: wp.array[wp.vec3i],
    leaves: wp.array[wp.vec3i],
    buckets: wp.array[int],
    masks: wp.array[wp.uint32],
):
    p = points[wp.tid()]
    leaf = _find(leaves, buckets, _shr(p, 3))
    local = _local(p, 3)
    wp.atomic_or(masks, (leaf << 4) + (local >> 5), wp.uint32(1) << wp.uint32(local & 31))


@wp.kernel
def _mask_counts(masks: wp.array[wp.uint32], counts: wp.array[int]):
    word = wp.tid()
    counts[word] = wp.bit_count(masks[word])


@wp.kernel
def _check_directory(coords: wp.array[wp.vec3i], directory: LeafDirectory, workers: int, summary: wp.array[int]):
    i = wp.tid()
    lower = coords[i]
    upper = lower
    error = int(0)
    for j in range(i, coords.shape[0], workers):
        p = coords[j]
        lower = wp.min(lower, p)
        upper = wp.max(upper, p)
        # A valid leaf's first and last voxel must both fit in vec3i.
        if wp.min(p) < -268435456 or wp.max(p) > 268435455:
            error |= 1
        elif find_leaf(directory, p * 8) != j:
            error |= 2
    if error:
        wp.atomic_or(summary, 0, error)
    for k in range(wp.static(3)):
        wp.atomic_min(summary, 1 + k, lower[k])
        wp.atomic_max(summary, 4 + k, upper[k])


def _directory_summary(coords, directory):
    # Reduce lookup errors and allocated bounds together; only seven integers return to the host.
    device = coords.device
    summary = wp.array([0, *([2**31 - 1] * 3), *([-(2**31)] * 3)], dtype=int, device=device)
    if len(coords):
        workers = min(len(coords), 65536)
        wp.launch(_check_directory, workers, [coords, directory, workers, summary], device=device, record_tape=False)
    return summary


def _check_coords(coords: wp.array, layout: str) -> None:
    if layout not in ("tree", "hash"):
        raise ValueError("layout must be 'tree' or 'hash'")
    _check_voxel_coords(coords)


def _build_directory(leaf_coords: wp.array, layout: str) -> LeafDirectory:
    """Build a directory of leaf IDs independently of voxel storage and rank width."""
    _check_coords(leaf_coords, layout)
    directory = LeafDirectory()
    directory.tree = int(layout == "tree")
    device = leaf_coords.device
    if layout == "tree":
        lower, lower_buckets, directory.lower_children = _parents(leaf_coords, 4)
        del lower_buckets
        directory.keys, root_buckets, directory.upper_children = _parents(lower, 5)
        # Parent deduplication already built a valid root map. Only rehash if
        # sizing by children would leave the resident directory oversized.
        directory.buckets = (
            root_buckets if len(root_buckets) == _capacity(len(directory.keys)) else _table(directory.keys)
        )
    else:
        directory.keys = leaf_coords
        directory.upper_children = wp.empty(0, dtype=int, device=device)
        directory.lower_children = wp.empty(0, dtype=int, device=device)
        directory.buckets = _table(directory.keys)
    if len(leaf_coords):
        # Collect extents in the same pass and readback that check the directory.
        # Local reduction bounds atomic traffic for large allocated domains.
        info = _directory_summary(leaf_coords, directory).numpy()
        error = int(info[0])
        if error & 1:
            raise ValueError("leaf coordinates must represent 8³ voxels within signed 32-bit coordinates")
        if error & 2:
            raise ValueError("leaf coordinates must be unique")
        directory.leaf_min = wp.vec3i(*info[1:4])
        directory.leaf_max = wp.vec3i(*info[4:7])
    else:
        directory.leaf_min = wp.vec3i(0)
        directory.leaf_max = wp.vec3i(-1)
    return directory


def _assemble(leaf_coords, directory, masks, bases, active_count):
    grid = Grid()
    grid.leaf_coords = leaf_coords
    grid.directory = directory
    grid.masks, grid.bases, grid.active_count = masks, bases, active_count
    return grid


@wp.kernel(enable_backward=False)
def _emit_box_leaves(origin: wp.vec3i, shape: wp.vec3i, offsets: wp.array[int], out: wp.array[wp.vec3i]):
    i = wp.tid()
    if not offsets.shape[0]:
        out[i] = _box_coord(origin, shape, i)
    elif offsets[i] != offsets[i + 1]:
        out[offsets[i]] = _box_coord(origin, shape, i)


def _box_leaves(origin, shape, flags=None, *, device=None):
    """Enumerate a z-contiguous leaf box, optionally compacting flags with a trailing sentinel."""
    size = math.prod(shape)
    if flags is None:
        count = size
        offsets = wp.empty(0, int, device=device)
    else:
        device = flags.device
        offsets, count = _scan_total(flags)
    if count * 512 > 2**31 - 1:
        raise ValueError("selected leaf blocks exceed signed 32-bit addressing")
    coords = wp.empty(count, wp.vec3i, device=device)
    if count:
        wp.launch(_emit_box_leaves, size, [origin, shape, offsets, coords], device=device, record_tape=False)
    return coords


def _slot_count(leaf_coords):
    count = len(leaf_coords) * 512
    if count > 2**31 - 1:
        raise ValueError("dense leaf addresses exceed signed 32-bit indices")
    return count


def _blocks_from_directory(leaf_coords, directory):
    """Attach dense ranks to an existing directory for the same ordered leaves."""
    count = _slot_count(leaf_coords)
    device = leaf_coords.device
    return _assemble(
        leaf_coords, directory, wp.empty(0, wp.uint32, device=device), wp.empty(0, int, device=device), count
    )


def _as_blocks(grid):
    if len(grid.masks):
        return _blocks_from_directory(grid.leaf_coords, grid.directory)
    return grid


def build_blocks(leaf_coords: wp.array, layout: str = "tree") -> Grid:
    """Build a grid of fully active 8³ blocks on the coordinate array's device.

    Args:
        leaf_coords: One-dimensional vec3i array of unique leaf coordinates.
            A leaf at c covers integer voxels 8*c through 8*c+7. The grid retains
            a reference to this array, which must stay unchanged after construction.
        layout: "tree" for 32³/16³ child tables or "hash" for direct leaf lookup.

    Each input leaf owns 512 consecutive voxel indices in z-contiguous order.
    The empty array builds an empty grid. Dense block addressing supports up
    to floor(INT32_MAX/512) leaves.
    """
    _check_coords(leaf_coords, layout)
    _slot_count(leaf_coords)
    return _blocks_from_directory(leaf_coords, _build_directory(leaf_coords, layout))


def _masked_grid(leaf_coords, masks, counts, layout):
    bases, count = _scan_total(counts)
    if count == len(leaf_coords) * 512:
        return build_blocks(leaf_coords, layout)
    return _assemble(leaf_coords, _build_directory(leaf_coords, layout), masks, bases, count)


def build_grid(leaf_coords: wp.array, active: wp.array, layout: str = "tree") -> Grid:
    """Build a topology with an explicit activity mask in input leaf/slot order.

    The flat bool or int32 array has 512 entries per unique leaf, z fastest.
    Nonzero entries are active. Active ranks are consecutive starting at zero.
    Empty leaves remain allocated. Construction reads scalar counts to size
    arrays on the coordinate device. Treat the retained leaf coordinates as immutable.
    """
    _check_coords(leaf_coords, layout)
    slots = _slot_count(leaf_coords)
    if not isinstance(active, wp.array) or active.dtype not in (wp.bool, wp.int32) or active.shape != (slots,):
        raise ValueError("expected 512 bool or int32 activity flags per leaf in one flat array")
    if active.device != leaf_coords.device:
        raise ValueError("activity flags must be on the coordinate device")
    _check_strides(active.shape, active.dtype, active.strides)
    words = slots // 32
    masks = wp.empty(words, wp.uint32, device=active.device)
    counts = wp.zeros(words + 1, int, device=active.device)
    if words:
        wp.launch(_pack, words, [active, masks, counts], device=active.device)
    return _masked_grid(leaf_coords, masks, counts, layout)


def build_from_voxels(voxels: wp.array, layout: str = "tree") -> Grid:
    """Build from arbitrary signed integer voxel coordinates, deduplicating repeated points.

    The compact order is local to this construction. Query voxel_index to
    populate external features. The input coordinate array can be released.
    """
    _check_coords(voxels, layout)
    device = voxels.device
    projected = wp.empty_like(voxels)
    if len(voxels):
        wp.launch(_project, len(voxels), [voxels, 3, projected], device=device)
    leaves, buckets = _unique_keys(projected)
    _slot_count(leaves)
    masks = wp.zeros(len(leaves) * 16, dtype=wp.uint32, device=device)
    counts = wp.zeros(len(masks) + 1, dtype=int, device=device)
    if len(voxels):
        wp.launch(_activate_points, len(voxels), [voxels, leaves, buckets, masks], device=device)
        wp.launch(_mask_counts, len(masks), [masks, counts], device=device)
    return _masked_grid(leaves, masks, counts, layout)
