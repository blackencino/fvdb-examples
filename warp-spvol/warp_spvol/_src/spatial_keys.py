# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Space-filling curve keys for active voxel coordinates."""

import warp as wp

from .grid import Grid
from .topology import _bound, active_bounds, active_voxels


@wp.func
def _spread(x: int):
    # Insert two zeros between consecutive bits of a nonnegative 21-bit integer.
    v = wp.uint64(x)
    v = (v | (v << wp.uint64(32))) & wp.uint64(0x1F00000000FFFF)
    v = (v | (v << wp.uint64(16))) & wp.uint64(0x1F0000FF0000FF)
    v = (v | (v << wp.uint64(8))) & wp.uint64(0x100F00F00F00F00F)
    v = (v | (v << wp.uint64(4))) & wp.uint64(0x10C30C30C30C30C3)
    return (v | (v << wp.uint64(2))) & wp.uint64(0x1249249249249249)


@wp.func
def _morton(x: int, y: int, z: int):
    return _spread(x) | (_spread(y) << wp.uint64(1)) | (_spread(z) << wp.uint64(2))


@wp.func
def _hilbert(p: wp.vec3i):
    # Skilling's axes-to-transpose transform: each high bit selects an
    # inversion or exchange of the less significant bits of two axes.
    for bit in range(20, 0, -1):
        high = 1 << bit
        low = high - 1
        for axis in range(wp.static(3)):
            if (p[axis] & high) != 0:
                p[0] ^= low
            else:
                swap = (p[0] ^ p[axis]) & low
                p[axis] ^= swap
                p[0] ^= swap
    # fVDB emits the transformed X bit first in each MSB-first Gray triplet.
    code = _morton(p[2], p[1], p[0])
    for k in range(wp.static(6)):
        code ^= code >> wp.uint64(1 << k)
    return code


@wp.kernel(enable_backward=False)
def _encode(points: wp.array[wp.vec3i], origin: wp.vec3i, hilbert: bool, reverse: bool, keys: wp.array[wp.int64]):
    i = wp.tid()
    p = points[i] - origin
    if reverse:
        p = wp.vec3i(p[2], p[1], p[0])
    if hilbert:
        keys[i] = wp.int64(_hilbert(p))
    else:
        keys[i] = wp.int64(_morton(p[0], p[1], p[2]))


def _fits(lower, upper, origin):
    return all(o <= lo and hi < o + 2**21 for lo, hi, o in zip(lower, upper, origin, strict=True))


def spatial_keys(grid: Grid, curve: str = "morton", *, axis_order: str = "xyz", origin=None) -> wp.array:
    """Encode active voxel coordinates into nonnegative int64 keys in compact rank order.

    Choose the fVDB 21-bit Morton or Hilbert curve. With axis_order="xyz",
    Morton places X in bit 0, Y in bit 1 and Z in bit 2. The Hilbert orientation
    matches fVDB's Grid.hilbert. With "zyx", exchange X and Z before encoding.

    The origin is an inclusive lower corner in voxel coordinates. By default
    it is the componentwise minimum of the active voxels. Supply a shared
    origin to compare keys from multiple grids. Every offset must be in
    [0, 2**21) on each axis. Both encodings are bijective in this cube and
    raise ValueError for coordinates outside it. An argsort of the keys gives
    compact ranks in curve order. Empty grids return an empty array. Masked
    grids read back six bounds unless their allocated leaves already fit a
    caller-supplied domain.
    """
    if curve not in ("morton", "hilbert") or axis_order not in ("xyz", "zyx"):
        raise ValueError("choose curve 'morton' or 'hilbert' and axis_order 'xyz' or 'zyx'")
    corner = None if origin is None else _bound(origin)
    device = grid.leaf_coords.device
    keys = wp.empty(grid.active_count, wp.int64, device=device)
    if not len(keys):
        return keys
    points = active_voxels(grid)
    lower = [8 * i for i in grid.directory.leaf_min]
    upper = [8 * i + 7 for i in grid.directory.leaf_max]
    if len(grid.masks) and (corner is None or not _fits(lower, upper, corner)):
        lower, upper = active_bounds(grid).numpy().tolist()
    if corner is None:
        corner = wp.vec3i(lower)
    if not _fits(lower, upper, corner):
        raise ValueError("active coordinates must lie within the chosen origin's 21-bit cube")
    wp.launch(
        _encode,
        len(keys),
        [points, corner, curve == "hilbert", axis_order == "zyx", keys],
        device=device,
        record_tape=False,
    )
    return keys
