# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Build sparse projective TSDF support from calibrated resident depth images."""

import math
from typing import Any

import numpy as np
import warp as wp

from ._array import _check_strides, _select_coords
from .active_morphology import dilate_topology
from .grid import Grid, _round_voxel_component, build_from_voxels, voxel_index
from .topology import active_voxels, combine_topology
from .tsdf import _check_feature_images, _check_images, _check_state, _matrix, integrate_tsdf


@wp.kernel(enable_backward=False)
def _unproject(
    depth: wp.array2d[float],
    confidence: wp.array2d[float],
    weighted: bool,
    inverse_projection: wp.mat33d,
    camera_to_voxel: wp.mat44d,
    points: wp.array[wp.vec3i],
    counts: wp.array[int],
    invalid: wp.array[int],
):
    i = wp.tid()
    y, x = i // depth.shape[1], i % depth.shape[1]
    z = depth[y, x]
    if not wp.isfinite(z) or z <= 0.0:
        return
    if weighted and (not wp.isfinite(confidence[y, x]) or confidence[y, x] <= 0.0):
        return
    camera = (inverse_projection * wp.vec3d(wp.float64(x), wp.float64(y), wp.float64(1))) * wp.float64(z)
    p = wp.transform_point(camera_to_voxel, camera)
    if not wp.isfinite(p):
        wp.atomic_or(invalid, 0, 1)
        return
    voxel = wp.vec3i()
    for axis in range(3):
        q = _round_voxel_component(p[axis])
        if q < wp.float64(-2147483648.0) or q > wp.float64(2147483647.0):
            wp.atomic_or(invalid, 0, 1)
            return
        voxel[axis] = int(q)
    points[i] = voxel
    counts[i] = 1


def depth_band(
    depth: wp.array,
    *,
    voxel_to_camera,
    intrinsics,
    truncation: float,
    pixel_weights: wp.array | None = None,
    layout: str = "tree",
) -> Grid:
    """Allocate a single-view TSDF band around unprojected positive, finite depth pixels.

    Pixel (column,row) denotes a camera ray through that integer screen coordinate.
    voxel_to_camera maps integer voxel centers to camera space, including their spacing.
    Each accepted point activates its nearest voxel center and a 26-connected band of
    radius ceil(truncation / smallest voxel spacing). Columns of the affine linear part
    specify the three voxel steps in camera units. Confidence must be finite and positive
    to allocate a pixel. Floating values on the resulting discrete topology can be
    differentiated independently.
    """
    _check_images(depth, pixel_weights)
    if not math.isfinite(truncation) or truncation <= 0:
        raise ValueError("truncation must be positive and finite")
    transform = _matrix(voxel_to_camera, 4, "voxel_to_camera")
    projection = _matrix(intrinsics, 3, "intrinsics")
    try:
        inverse_transform = np.linalg.inv(transform)
        inverse_projection = np.linalg.inv(projection)
    except np.linalg.LinAlgError as error:
        raise ValueError("camera and intrinsics must be invertible") from error
    if not np.isfinite(inverse_transform).all() or not np.isfinite(inverse_projection).all():
        raise ValueError("camera and intrinsics must have finite inverses")
    n = math.prod(depth.shape)
    if n >= 2**31 - 1:
        raise ValueError("depth image exceeds signed 32-bit addressing")
    device = depth.device
    points = wp.empty(n, wp.vec3i, device=device)
    if n:
        counts = wp.zeros(n + 1, int, device=device)
        invalid = wp.zeros(1, int, device=device)
        wp.launch(
            _unproject,
            n,
            [
                depth,
                pixel_weights,
                pixel_weights is not None,
                wp.mat33d(inverse_projection),
                wp.mat44d(inverse_transform),
                points,
                counts,
                invalid,
            ],
            device=device,
            record_tape=False,
        )
        points = _select_coords(points, counts)
        if len(points) != n and invalid.numpy()[0]:
            raise ValueError("an unprojected voxel is outside signed int32 coordinates")
    grid = build_from_voxels(points, layout)
    if not grid.active_count:
        return grid
    spacing = min(math.hypot(*col) for col in transform[:3, :3].T)
    width = float(truncation) / spacing
    # Even in an int32 lattice corner, one seed reaches at least (radius+1)^3 voxels.
    if not math.isfinite(width) or (math.ceil(width) + 1) ** 3 > 2**31 - 1:
        raise ValueError("the truncation band exceeds signed 32-bit voxel addressing")
    return dilate_topology(grid, max(1, math.ceil(width)))


@wp.kernel
def _copy_prior(
    target: Grid,
    points: wp.array[wp.vec3i],
    values: wp.array[float],
    weights: wp.array[float],
    out_values: wp.array[float],
    out_weights: wp.array[float],
):
    i = wp.tid()
    rank = voxel_index(target, points[i])
    out_values[rank] = values[i]
    out_weights[rank] = weights[i]


@wp.kernel
def _copy_features(target: Grid, points: wp.array[wp.vec3i], source: wp.array2d[Any], out: wp.array2d[Any]):
    i = wp.tid()
    rank = voxel_index(target, points[i])
    for c in range(source.shape[1]):
        out[rank, c] = source[i, c]


def integrate_depth_map(
    grid: Grid,
    tsdf: wp.array,
    weights: wp.array,
    depth: wp.array,
    *,
    voxel_to_camera,
    intrinsics,
    truncation: float,
    pixel_weights: wp.array | None = None,
    features: wp.array | None = None,
    feature_image: wp.array | None = None,
) -> tuple[Grid, wp.array, wp.array] | tuple[Grid, wp.array, wp.array, wp.array]:
    """Grow a TSDF grid from one depth image, then fuse it into TSDF values and weights.

    An empty grid and two empty float32 arrays start a reconstruction. Feed all three
    outputs back for the next view. Old voxels are matched by coordinate, new voxels
    start at zero value and weight, and previously active voxels stay allocated. Camera
    and observation arguments follow integrate_tsdf. The output sidecars retain their
    Warp Tape gradients with the selected active set held fixed. To fuse registered
    RGB or other channels, pass both features and feature_image as in integrate_tsdf.
    This appends fused feature rows to the return tuple. Start an empty feature map
    with shape (0, channels). New feature rows start at zero.
    """
    _check_state(grid, tsdf, weights)
    _check_images(depth, pixel_weights)
    _check_feature_images(grid, depth, features, feature_image)
    device = grid.leaf_coords.device
    if depth.device != device:
        raise ValueError("all arrays must be on the same device as the grid")
    camera = {
        "voxel_to_camera": voxel_to_camera,
        "intrinsics": intrinsics,
        "truncation": truncation,
        "pixel_weights": pixel_weights,
    }
    band = depth_band(depth, layout="tree" if grid.directory.tree else "hash", **camera)
    if not band.active_count:
        return grid, *integrate_tsdf(
            grid, tsdf, weights, depth, features=features, feature_image=feature_image, **camera
        )
    target = band if not grid.active_count else combine_topology(grid, band, "union")
    old_values = wp.zeros(target.active_count, float, device=device, requires_grad=tsdf.requires_grad)
    old_weights = wp.zeros(target.active_count, float, device=device, requires_grad=weights.requires_grad)
    old_features = None
    if features is not None:
        shape = (target.active_count, features.shape[1])
        _check_strides(shape, features.dtype)
        old_features = wp.zeros(shape, features.dtype, device=device, requires_grad=features.requires_grad)
    if grid.active_count:
        points = active_voxels(grid)
        wp.launch(_copy_prior, len(points), [target, points, tsdf, weights], [old_values, old_weights], device=device)
        if old_features is not None:
            wp.launch(_copy_features, len(points), [target, points, features], [old_features], device=device)
    return target, *integrate_tsdf(
        target, old_values, old_weights, depth, features=old_features, feature_image=feature_image, **camera
    )
