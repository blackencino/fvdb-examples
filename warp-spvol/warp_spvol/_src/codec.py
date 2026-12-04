# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Per-leaf quantization for resident scalar fields."""

import math
import operator
from functools import cache

import warp as wp

from warp_spvol._src.field import (
    ValueField,
    _cell_origin,
    _Corners,
    _in_lattice,
    _inactive_value,
    _trilinear,
)
from warp_spvol._src.grid import Grid, _corner_address, rank_from_address, voxel_address

from ._arithmetic import sum_error
from ._array import _scan_total


@wp.struct
class QuantizedField:
    """Fixed-point codes packed least significant bit first, or raw float32 words."""

    grid: Grid
    widths: wp.array[wp.int32]
    offsets: wp.array[wp.int32]
    ranges: wp.array[wp.vec2d]
    words: wp.array[wp.uint32]
    _raw: wp.array[wp.float32]
    background: wp.float32
    tile_signs: wp.array[wp.int8]
    _negative_slots: wp.array[wp.uint32]
    tile_origin: wp.vec3i
    tile_shape: wp.vec3i


@cache
def _dither_thresholds():
    # NanoVDB's DitherLUT orders the ranks 1..512 by subdividing an 8-cube.
    # Each parent flips its octant order with the low bits of Wang's integer hash.
    # Use the generated rank/513 thresholds before rounding them for a printed lookup table.
    order = (0, 4, 6, 2, 5, 1, 3, 7)
    thresholds = [0.0] * 512

    def subdivide(x, y, z, depth, rank):
        slot = ((x << depth) | y) << depth | z
        if depth == 3:
            thresholds[slot] = rank / 513.0
            return
        key = (slot + ~(slot << 16)) & 0xFFFFFFFF
        key ^= key >> 5
        key = (key + (key << 3)) & 0xFFFFFFFF
        key ^= key >> 13
        key = (key + ~(key << 9)) & 0xFFFFFFFF
        flip = (key ^ (key >> 17)) & 7
        for child in range(8):
            child_rank = rank + (order[child ^ flip] << (3 * depth))
            subdivide(2 * x + (child >> 2), 2 * y + ((child >> 1) & 1), 2 * z + (child & 1), depth + 1, child_rank)

    subdivide(0, 0, 0, 0, 1)
    return tuple(thresholds)


@wp.func
def _encode(value: float, transform: wp.vec2d, highest: int, slot: int, thresholds: wp.array[wp.float64]):
    normalized = (wp.float64(value) - transform[0]) / transform[1]
    if thresholds.shape[0]:
        return wp.clamp(int(wp.floor(normalized + thresholds[slot])), 0, highest)
    return wp.clamp(int(wp.round(normalized)), 0, highest)


@wp.func
def _decode(code: int, transform: wp.vec2d):
    return float(transform[0] + wp.float64(code) * transform[1])


@wp.func
def _within_tolerance(a: float, b: float, tolerance: wp.float64):
    # When the rounded difference lands exactly on the boundary, FastTwoSum
    # recovers the sign of its residual, including at opposite float32 extremes.
    x = wp.float64(a)
    y = -wp.float64(b)
    difference = x + y
    if wp.abs(difference) == tolerance:
        residual = sum_error(x, y, difference)
        return residual == wp.float64(0.0) or (residual < wp.float64(0.0)) == (difference > wp.float64(0.0))
    return wp.abs(difference) < tolerance


@wp.func
def _leaf_fits(
    field: ValueField,
    leaf: int,
    transform: wp.vec2d,
    highest: int,
    tolerance: wp.float64,
    thresholds: wp.array[wp.float64],
):
    for slot in range(512):
        address = (leaf << 9) + slot
        if rank_from_address(field.grid, address) >= 0:
            value = field.values[address]
            code = _encode(value, transform, highest, slot, thresholds)
            if not _within_tolerance(value, _decode(code, transform), tolerance):
                return False
    return True


@wp.kernel(enable_backward=False)
def _leaf_ranges(
    field: ValueField,
    widths: wp.array[int],
    tolerance: wp.float64,
    thresholds: wp.array[wp.float64],
    ranges: wp.array[wp.vec2d],
    counts: wp.array[int],
    error: wp.array[int],
):
    leaf = wp.tid()
    width = widths[leaf]
    if width < 1 or width > 32 or (width & (width - 1)) != 0:
        wp.atomic_or(error, 0, 1)
        return
    low = float(math.inf)
    high = -float(math.inf)
    for slot in range(512):
        address = (leaf << 9) + slot
        if rank_from_address(field.grid, address) >= 0:
            v = field.values[address]
            if not wp.isfinite(v):
                wp.atomic_or(error, 0, 2)
                return
            low = wp.min(low, v)
            high = wp.max(high, v)
    if low > high:
        low = 0.0
        high = 0.0
    span = wp.float64(high) - wp.float64(low)
    transform = wp.vec2d(wp.float64(low), wp.float64(0.0))
    if span > wp.float64(0.0):
        while width < 32:
            highest = (1 << width) - 1
            transform[1] = span / wp.float64(highest)
            if tolerance < wp.float64(0.0) or _leaf_fits(field, leaf, transform, highest, tolerance, thresholds):
                break
            width *= 2
    widths[leaf] = width
    ranges[leaf] = transform
    counts[leaf] = 16 * width


@wp.kernel(enable_backward=False)
def _pack_leaf_words(field: ValueField, result: QuantizedField, thresholds: wp.array[wp.float64]):
    leaf, word = wp.tid()
    bits = result.widths[leaf]
    if word >= 16 * bits:
        return
    index = result.offsets[leaf] + word
    if bits == 32:
        address = (leaf << 9) + word
        if rank_from_address(field.grid, address) >= 0:
            result._raw[index] = field.values[address]
        else:
            result._raw[index] = 0.0
        return
    per_word = 32 // bits
    transform = result.ranges[leaf]
    packed = wp.uint32(0)
    if transform[1] > wp.float64(0.0):
        highest = (1 << bits) - 1
        for lane in range(per_word):
            address = (leaf << 9) + word * per_word + lane
            if rank_from_address(field.grid, address) >= 0:
                code = _encode(field.values[address], transform, highest, address & 511, thresholds)
                packed = packed | (wp.uint32(code) << wp.uint32(lane * bits))
    result.words[index] = packed


def quantize_field(
    field: ValueField, bits: int | wp.array | None = None, *, tolerance: float | None = None, dither: bool = False
) -> QuantizedField:
    """Encode finite active values with a fixed width or an absolute error tolerance.

    The default uses 8 bits. Supply 1, 2, 4, 8, 16, or 32 bits per voxel as
    an integer or a flat int32 Warp array of widths per leaf. With a finite
    nonnegative tolerance in field units, each leaf uses the smallest width
    whose decoded float32 values meet the bound at every active voxel.
    A 32-bit leaf retains the original floats. Empty and constant leaves use
    one bit in tolerance mode. The result retains topology and background tiles
    and owns its packed values and widths. Encoding is discrete.

    With dither=True, a deterministic pattern of 512 rounding thresholds
    repeats in each aligned leaf. The tolerance check uses the same thresholds
    as packing. Decoding uses the usual leaf scale and packed codes.
    """
    n = len(field.grid.leaf_coords)
    device = field.values.device
    if tolerance is None:
        tolerance = -1.0
        if bits is None:
            bits = 8
    else:
        if bits is not None:
            raise ValueError("specify either bits or tolerance")
        tolerance = float(tolerance)
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        bits = 1
    allowed = (1, 2, 4, 8, 16, 32)
    if isinstance(bits, wp.array):
        if bits.shape != (n,) or bits.device != device or bits.dtype != wp.int32:
            raise ValueError("expected one int32 width per leaf on the field device")
        widths = wp.clone(bits)
        max_width = 32
    else:
        width = operator.index(bits)
        if width not in allowed:
            raise ValueError(f"quantization widths must be in {allowed}")
        widths = wp.full(n, width, dtype=int, device=device)
        max_width = 32 if tolerance >= 0 else width
    thresholds = wp.array(_dither_thresholds(), dtype=wp.float64, device=device) if dither and n else None
    ranges = wp.empty(n, wp.vec2d, device=device)
    counts = wp.zeros(n + 1, int, device=device)
    if n:
        error = wp.zeros(1, int, device=device)
        wp.launch(
            _leaf_ranges,
            n,
            [field, widths, tolerance, thresholds, ranges, counts, error],
            device=device,
            record_tape=False,
        )
        flags = int(error.numpy()[0])
        if flags & 1:
            raise ValueError(f"quantization widths must be in {allowed}")
        if flags & 2:
            raise ValueError("active values must be finite for quantization")
    offsets, total = _scan_total(counts)
    result = QuantizedField()
    result.grid, result.widths, result.offsets = field.grid, widths, offsets
    result.ranges, result.words = ranges, wp.empty(total, wp.uint32, device=device)
    result._raw = result.words.view(wp.float32)
    result.background, result.tile_signs = field.background, field.tile_signs
    result.tile_origin, result.tile_shape = field.tile_origin, field.tile_shape
    result._negative_slots = field._negative_slots
    if n:
        wp.launch(_pack_leaf_words, (n, 16 * max_width), [field, result, thresholds], device=device, record_tape=False)
    return result


@wp.func
def _read_code(field: QuantizedField, p: wp.vec3i, address: int):
    if rank_from_address(field.grid, address) < 0:
        return _inactive_value(field, p, address)
    leaf = address >> 9
    width = field.widths[leaf]
    if width == 32:
        return field._raw[field.offsets[leaf] + (address & 511)]
    bit = (address & 511) * width
    word = field.words[field.offsets[leaf] + (bit >> 5)]
    code = (word >> wp.uint32(bit & 31)) & wp.uint32((1 << width) - 1)
    return _decode(int(code), field.ranges[leaf])


@wp.func
def read_quantized(field: QuantizedField, p: wp.vec3i) -> float:
    """Decode an integer voxel or its background without materializing float leaves."""
    return _read_code(field, p, voxel_address(field.grid, p))


@wp.func
def sample_quantized(field: QuantizedField, x: wp.vec3) -> float:
    """Trilinearly interpolate decoded values in voxel coordinates, differentiably in x."""
    if not _in_lattice(x):
        return field.background
    base = _cell_origin(x)
    frac = x - wp.vec3(base)
    slot = voxel_address(field.grid, base)
    corners = _Corners()
    for k in range(wp.static(8)):
        d = wp.vec3i(k >> 2, (k >> 1) & 1, k & 1)
        corners[k] = _read_code(field, base + d, _corner_address(field.grid, base, slot, d))
    return _trilinear(corners, frac)
