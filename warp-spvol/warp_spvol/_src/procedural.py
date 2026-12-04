# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Sample user-defined scalar fields on bounded integer lattices."""

import math
from functools import cache
from typing import Any

import warp as wp

from ._array import _box_coord, _box_offset, _check_strides, _in_box
from .field import ValueField, value_field
from .grid import _box_leaves, build_grid, slot_coord
from .topology import _bound


@cache
def _evaluation_kernel(function, with_parameters):
    @wp.kernel(module="unique")
    def evaluate(origin: wp.vec3i, shape: wp.vec3i, parameters: Any, values: wp.array[float]):
        i = wp.tid()
        p = _box_coord(origin, shape, i)
        if wp.static(with_parameters):
            values[i] = function(p, parameters)
        else:
            values[i] = function(p)

    return evaluate


@wp.kernel(enable_backward=False)
def _mark_leaves(
    origin: wp.vec3i,
    shape: wp.vec3i,
    tiles: wp.vec3i,
    tile_shape: wp.vec3i,
    values: wp.array[float],
    background: float,
    flags: wp.array[int],
):
    i = wp.tid()
    if values[i] != background:
        p = _box_coord(origin, shape, i)
        tile = wp.vec3i(p[0] >> 3, p[1] >> 3, p[2] >> 3)
        wp.atomic_max(flags, _box_offset(tile, tiles, tile_shape), 1)


@wp.kernel
def _copy_blocks(
    coords: wp.array[wp.vec3i],
    lower: wp.vec3i,
    upper: wp.vec3i,
    shape: wp.vec3i,
    background: float,
    samples: wp.array[float],
    values: wp.array[float],
    active: wp.array[bool],
):
    i = wp.tid()
    p = slot_coord(coords[i >> 9], i)
    value = background
    on = False
    if _in_box(p, lower, upper):
        value = samples[_box_offset(p, lower, shape)]
        on = value != background
    values[i] = wp.where(on, value, background)
    active[i] = on


def field_from_function(
    function: wp.Function,
    lower,
    upper,
    *,
    parameters: wp.array | None = None,
    background: float = 0.0,
    layout: str = "tree",
    device=None,
) -> ValueField:
    """Evaluate a Warp function at every voxel in the inclusive integer box.

    Supply a pure `@wp.func` returning float32, with signature `f(p: wp.vec3i)`
    or `f(p: wp.vec3i, parameters)` when passing a Warp parameter array. By
    default the output follows the parameter device, or Warp's current device.

    Inside the box, only values unequal to the float32 background are active.
    NaN compares unequal to every value, including itself. An inverted
    box is empty. Constant active regions use ordinary value blocks. The
    function runs once per voxel and temporarily stores one float per boxed
    voxel. Tape differentiates active samples with membership held fixed.
    """
    if not isinstance(function, wp.Function):
        raise TypeError("function must be a Warp @wp.func")
    if layout not in ("tree", "hash"):
        raise ValueError("layout must be 'tree' or 'hash'")
    if parameters is not None:
        if not isinstance(parameters, wp.array):
            raise TypeError("parameters must be a Warp array")
        if device is None:
            device = parameters.device
        if wp.get_device(device) != parameters.device:
            raise ValueError("parameters must reside on the output device")
        _check_strides(parameters.shape, parameters.dtype, parameters.strides)
    device = wp.get_device(device)
    lo, hi = _bound(lower), _bound(upper)
    dims = tuple(max(0, hi[i] - lo[i] + 1) for i in range(3))
    count = math.prod(dims)
    if count > 2**31 - 1:
        raise ValueError("the sample box exceeds signed 32-bit addressing")
    requires_grad = parameters is not None and parameters.requires_grad
    if count:
        shape = wp.vec3i(*dims)
        origin = wp.vec3i(*(lo[i] >> 3 for i in range(3)))
        tiles = tuple((hi[i] >> 3) - origin[i] + 1 for i in range(3))
        samples = wp.empty(count, float, device=device, requires_grad=requires_grad)
        kernel = _evaluation_kernel(function, parameters is not None)
        wp.launch(kernel, count, [lo, shape, parameters if parameters is not None else 0, samples], device=device)
        flags = wp.zeros(math.prod(tiles) + 1, int, device=device)
        tile_shape = wp.vec3i(*tiles)
        wp.launch(
            _mark_leaves,
            count,
            [lo, shape, origin, tile_shape, samples, background, flags],
            device=device,
            record_tape=False,
        )
        coords = _box_leaves(origin, tile_shape, flags)
    else:
        coords = wp.empty(0, wp.vec3i, device=device)
    size = 512 * len(coords)
    values = wp.empty(size, float, device=device, requires_grad=requires_grad)
    active = wp.empty(size, bool, device=device)
    if size:
        wp.launch(_copy_blocks, size, [coords, lo, hi, shape, background, samples, values, active], device=device)
    return value_field(build_grid(coords, active, layout), values, background)
