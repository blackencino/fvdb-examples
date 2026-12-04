# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Array operations shared by topology, geometry and feature operators."""

import math
from ctypes import c_float

import warp as wp
from warp.utils import array_scan


def _float_at_precision(value, dtype):
    """Round a host scalar as it will be passed to a float32 or float64 kernel."""
    value = float(value)
    return c_float(value).value if dtype == wp.float32 else value


@wp.func
def _box_offset(p: wp.vec3i, origin: wp.vec3i, shape: wp.vec3i):
    q = p - origin
    return (q[0] * shape[1] + q[1]) * shape[2] + q[2]


@wp.func
def _box_coord(origin: wp.vec3i, shape: wp.vec3i, i: int):
    ny, nz = shape[1], shape[2]
    return origin + wp.vec3i((i // nz) // ny, (i // nz) % ny, i % nz)


@wp.func
def _in_box(p: wp.vec3i, lo: wp.vec3i, hi: wp.vec3i):
    for axis in range(wp.static(3)):
        if p[axis] < lo[axis] or p[axis] > hi[axis]:
            return False
    return True


def _check_strides(shape, dtype, strides=None):
    # Warp 1.20 stores device array byte strides in signed int32, even when
    # the complete array fits in device memory. A singleton axis never steps.
    if 0 in shape:
        return
    if strides is None:
        size = wp.types.type_size_in_bytes(dtype)
        strides = [size * math.prod(shape[i + 1 :]) for i in range(len(shape))]
    if any(n > 1 and not -(2**31) <= stride < 2**31 for n, stride in zip(shape, strides, strict=True)):
        raise ValueError("an array byte stride exceeds Warp's signed int32 addressing")


def _check_voxel_coords(coords, device=None, name="coordinates"):
    if not isinstance(coords, wp.array) or coords.ndim != 1 or coords.dtype != wp.vec3i:
        raise ValueError(f"{name} must be a 1D vec3i array")
    if device is not None and coords.device != device:
        raise ValueError(f"{name} must be on the grid device")
    _check_strides(coords.shape, coords.dtype, coords.strides)


def _scan_total(counts):
    """Consume a count buffer with a trailing sentinel. Return the offsets and total."""
    array_scan(counts, counts, inclusive=False)
    return counts, int(counts[-1:].numpy()[0])


@wp.kernel(enable_backward=False)
def _scatter_coords(points: wp.array[wp.vec3i], offsets: wp.array[int], out: wp.array[wp.vec3i]):
    i = wp.tid()
    if offsets[i] != offsets[i + 1]:
        out[offsets[i]] = points[i]


def _select_coords(points, flags):
    """Compact coordinates in input order from 0/1 flags with a trailing zero."""
    offsets, count = _scan_total(flags)
    if count == len(points):
        return points
    out = wp.empty(count, wp.vec3i, device=points.device)
    if count:
        wp.launch(_scatter_coords, len(points), [points, offsets, out], device=points.device, record_tape=False)
    return out
