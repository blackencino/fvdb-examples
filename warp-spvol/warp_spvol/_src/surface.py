# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""First contact and thickness of a negative-inside scalar field along voxel columns."""

import math
import operator

import warp as wp

from .field import ValueField, sample_value


@wp.func
def _at(field: ValueField, xy: wp.vec2, z: int):
    return sample_value(field, wp.vec3(xy[0], xy[1], float(z)))


@wp.func
def _fraction(a: wp.float64, b: wp.float64):
    return float(a / (a - b))


@wp.kernel(enable_backward=False)
def _select(field: ValueField, xy: wp.array[wp.vec2], bottom: int, top: int, level: float, slab: wp.array[int]):
    i = wp.tid()
    a = wp.float64(_at(field, xy[i], top)) - wp.float64(level)
    slab[i] = -1
    for step in range(top - bottom):
        z = top - step
        b = wp.float64(_at(field, xy[i], z - 1)) - wp.float64(level)
        if (a > wp.float64(0) and b <= wp.float64(0)) or (step == 0 and a == wp.float64(0) and b < wp.float64(0)):
            slab[i] = step
            break
        a = b


@wp.kernel
def _height(
    field: ValueField, xy: wp.array[wp.vec2], top: int, level: float, slab: wp.array[int], height: wp.array[float]
):
    i = wp.tid()
    if slab[i] >= 0:
        z = top - slab[i]
        a = wp.float64(_at(field, xy[i], z)) - wp.float64(level)
        b = wp.float64(_at(field, xy[i], z - 1)) - wp.float64(level)
        height[i] = float(z) - _fraction(a, b)
    else:
        height[i] = 0.0


@wp.kernel
def _thickness(field: ValueField, xy: wp.array[wp.vec2], bottom: int, top: int, level: float, out: wp.array[float]):
    i = wp.tid()
    length = float(0)
    # Each slab is independent. This also keeps Warp's reverse loop free of loop-carried endpoint values.
    for step in range(top - bottom):
        z = bottom + step
        a = wp.float64(_at(field, xy[i], z)) - wp.float64(level)
        b = wp.float64(_at(field, xy[i], z + 1)) - wp.float64(level)
        if a < wp.float64(0):
            if b <= wp.float64(0):
                length += 1.0
            else:
                length += _fraction(a, b)
        elif b < wp.float64(0):
            length += 1.0 - _fraction(a, b)
    out[i] = length


def _bounds(field, xy, bottom, top, level):

    bottom, top = operator.index(bottom), operator.index(top)
    if not -(2**24) <= bottom < top <= 2**24 or not math.isfinite(level):
        raise ValueError("expected ordered, exactly float32-representable integer heights and a finite level")
    if xy.ndim != 1 or xy.dtype != wp.vec2 or xy.device != field.values.device:
        raise ValueError("xy must be a 1D vec2 array on the field device")
    return bottom, top


def surface_height(
    field: ValueField, xy: wp.array, bottom: int, top: int, level: float = 0.0
) -> tuple[wp.array, wp.array]:
    """Find the first above-to-inside crossing when descending from top to bottom.

    Returns (height, slab). Slab is the zero-based step below top, or -1 on a miss
    (the corresponding height is zero). Heights and xy coordinates use voxel units.
    Tape differentiates the interpolation within the selected slab. A column already
    inside at top can hit again after it exits and subsequently re-enters. A sample
    exactly on the surface at top counts as a hit when the next sample is inside.
    """
    bottom, top = _bounds(field, xy, bottom, top, level)
    device = xy.device
    slab = wp.empty(len(xy), int, device=device)
    heights = wp.empty(len(xy), float, device=device, requires_grad=xy.requires_grad or field.values.requires_grad)
    if len(xy):
        wp.launch(_select, len(xy), [field, xy, bottom, top, level], [slab], device=device, record_tape=False)
        wp.launch(_height, len(xy), [field, xy, top, level, slab], [heights], device=device)
    return heights, slab


def surface_thickness(field: ValueField, xy: wp.array, bottom: int, top: int, level: float = 0.0) -> wp.array:
    """Integrate all sublevel intervals of the trilinear field along vertical columns in voxel units."""
    bottom, top = _bounds(field, xy, bottom, top, level)
    out = wp.empty(len(xy), float, device=xy.device, requires_grad=xy.requires_grad or field.values.requires_grad)
    if len(xy):
        wp.launch(_thickness, len(xy), [field, xy, bottom, top, level], [out], device=xy.device)
    return out
