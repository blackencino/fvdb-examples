# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Integrate calibrated depth images on a resident sparse voxel grid."""

import math

import numpy as np
import warp as wp

from warp_spvol._src.grid import Grid, rank_from_address, slot_coord

from ._array import _check_strides


@wp.func
def _observation(
    voxel: wp.vec3i,
    voxel_to_camera: wp.mat44d,
    intrinsics: wp.mat33d,
    depth: wp.array2d[float],
    pixel_weights: wp.array2d[float],
    weighted: bool,
    truncation: wp.float64,
):
    camera = wp.transform_point(voxel_to_camera, wp.vec3d(voxel))
    z = camera[2]
    if not wp.isfinite(camera) or z <= wp.float64(0):
        return wp.vec2(0.0), wp.vec2i(0)
    screen = intrinsics * camera
    u = screen[0] / z
    v = screen[1] / z
    if not (
        u >= wp.float64(0) and u < wp.float64(depth.shape[1]) and v >= wp.float64(0) and v < wp.float64(depth.shape[0])
    ):
        return wp.vec2(0.0), wp.vec2i(0)
    x = int(u)
    y = int(v)
    d = depth[y, x]
    if not wp.isfinite(d) or d <= 0.0:
        return wp.vec2(0.0), wp.vec2i(0)
    delta = wp.float64(d) - z
    if delta <= -truncation:
        return wp.vec2(0.0), wp.vec2i(0)
    weight = float(1.0)
    if weighted:
        weight = pixel_weights[y, x]
        if not wp.isfinite(weight) or weight <= 0.0:
            return wp.vec2(0.0), wp.vec2i(0)
    return wp.vec2(float(wp.min(wp.float64(1), delta / truncation)), weight), wp.vec2i(x, y)


@wp.func
def _blend(prior: float, old_weight: float, value: float, weight: float, total: wp.float64):
    if old_weight == 0.0 and not wp.isfinite(prior):
        return value
    return float((wp.float64(prior) * wp.float64(old_weight) + wp.float64(value) * wp.float64(weight)) / total)


def _make_integrate(channels, dtype):
    @wp.kernel
    def integrate(
        grid: Grid,
        tsdf: wp.array[float],
        weights: wp.array[float],
        depth: wp.array2d[float],
        pixel_weights: wp.array2d[float],
        weighted: bool,
        voxel_to_camera: wp.mat44d,
        intrinsics: wp.mat33d,
        truncation: wp.float64,
        features: wp.array2d[dtype],
        feature_image: wp.array3d[dtype],
        out_tsdf: wp.array[float],
        out_weights: wp.array[float],
        out_features: wp.array2d[dtype],
    ):
        i = wp.tid()
        rank = rank_from_address(grid, i)
        if rank < 0:
            return
        voxel = slot_coord(grid.leaf_coords[i >> 9], i)
        obs, pixel = _observation(voxel, voxel_to_camera, intrinsics, depth, pixel_weights, weighted, truncation)
        value = tsdf[rank]
        old_weight = weights[rank]
        total = wp.float64(old_weight) + wp.float64(obs[1])
        if obs[1] > 0.0:
            value = _blend(value, old_weight, obs[0], obs[1], total)
        out_tsdf[rank] = value
        out_weights[rank] = float(total)
        if wp.static(channels):
            for c in range(features.shape[1]):
                f = float(features[rank, c])
                if obs[1] > 0.0:
                    f = _blend(f, old_weight, float(feature_image[pixel[1], pixel[0], c]), obs[1], total)
                out_features[rank, c] = dtype(f)

    return integrate


_integrate = _make_integrate(False, wp.float32)
_with_features = {dtype: _make_integrate(True, dtype) for dtype in (wp.float32, wp.uint8)}


def _matrix(value, size, name):
    a = np.asarray(value, dtype=np.float64)
    if isinstance(value, (wp.mat33, wp.mat33d, wp.mat44, wp.mat44d)):
        a = a.reshape((len(value[0]),) * 2)
    if a.shape != (size, size) or not np.isfinite(a).all() or not np.array_equal(a[-1], np.eye(size)[-1]):
        raise ValueError(f"{name} must be a finite {size}x{size} matrix with last row {np.eye(size)[-1].tolist()}")
    return a


def _check_state(grid, tsdf, weights):
    for name, array in (("tsdf", tsdf), ("weights", weights)):
        if (
            not isinstance(array, wp.array)
            or array.dtype != wp.float32
            or array.shape != (int(grid.active_count),)
            or array.device != grid.leaf_coords.device
        ):
            raise ValueError(f"{name} must be a flat float32 array with one entry per active voxel on the grid device")


def _check_images(depth, pixel_weights):
    if not isinstance(depth, wp.array) or depth.dtype != wp.float32 or depth.ndim != 2:
        raise ValueError("depth must be a 2D float32 image")
    if pixel_weights is not None and (
        not isinstance(pixel_weights, wp.array)
        or pixel_weights.dtype != wp.float32
        or pixel_weights.shape != depth.shape
        or pixel_weights.device != depth.device
    ):
        raise ValueError("pixel_weights must be a float32 image matching depth on its device")


def _check_feature_images(grid, depth, features, feature_image):
    if features is None and feature_image is None:
        return
    if not (
        isinstance(features, wp.array)
        and features.dtype in _with_features
        and features.ndim == 2
        and features.shape[0] == grid.active_count
        and features.shape[1] > 0
        and features.device == depth.device
    ):
        raise ValueError(
            "features must have shape (active_count, channels) and dtype float32 or uint8 on the depth device"
        )
    if not (
        isinstance(feature_image, wp.array)
        and feature_image.dtype == features.dtype
        and feature_image.shape == (*depth.shape, features.shape[1])
        and feature_image.device == depth.device
    ):
        raise ValueError("feature_image must match the depth image, feature channel count, dtype and device")
    for a in (features, feature_image):
        _check_strides(a.shape, a.dtype, a.strides)
    _check_strides(features.shape, features.dtype)


def integrate_tsdf(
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
) -> tuple[wp.array, wp.array] | tuple[wp.array, wp.array, wp.array]:
    """Fuse one depth image into normalized TSDF values and accumulated weights.

    The returned float32 arrays use the grid's compact active-voxel order.
    Apply successive views by passing both outputs into the next call.
    A voxel with zero weight is unknown. Set its initial TSDF to any fill
    value. The first valid observation replaces that fill value. A finite
    fill preserves the right derivative with respect to zero prior weight.
    A nonfinite fill has no defined such derivative and contributes zero.

    Args:
        grid: Destination topology. Only existing active voxels receive updates.
        tsdf: Flat float32 prior TSDF in [-1, 1] at observed voxels.
        weights: Flat float32 prior weights, nonnegative and finite. Accumulated
            weights must fit in float32.
        depth: Float32 image of camera-axis depth. Nonpositive and nonfinite
            pixels are missing measurements.
        voxel_to_camera: Affine 4x4 matrix mapping integer voxel centers into
            camera space. Include voxel spacing, grid origin and camera pose.
        intrinsics: Pinhole 3x3 matrix with last row (0, 0, 1). Projected
            coordinates in [0, width) x [0, height) select a pixel by floor.
        truncation: Positive length in the same units as depth. For offset
            depth - camera_z > -truncation, fuse min(1, offset / truncation)
            into the weighted mean. Other voxels retain their previous state.
        pixel_weights: Optional float32 confidence image, defaulting to one.
            Nonpositive and nonfinite confidence skips the measurement.
        features: Optional (active_count, C) float32 or uint8 prior feature rows.
        feature_image: Matching (height, width, C) observations. Pass both feature
            arrays to append fused rows to the return tuple. Each channel uses the
            TSDF observation's pixel and confidence, including in visible free space.
            Float features support Tape. Byte features truncate the weighted mean at
            each update. Valid pixels must supply finite features; mask missing
            features with zero confidence to skip that pixel's entire observation.

    Tape differentiates TSDF, depth and weights on each smooth branch, with
    fixed topology, camera calibration and pixel assignment.
    """
    device = grid.leaf_coords.device
    if not math.isfinite(truncation) or truncation <= 0:
        raise ValueError("truncation must be positive and finite")
    _check_state(grid, tsdf, weights)
    _check_images(depth, pixel_weights)
    if depth.device != device:
        raise ValueError("all arrays must be on the same device as the grid")
    arrays = (tsdf, weights, depth) if pixel_weights is None else (tsdf, weights, depth, pixel_weights)
    _check_feature_images(grid, depth, features, feature_image)
    transform = wp.mat44d(_matrix(voxel_to_camera, 4, "voxel_to_camera"))
    projection = wp.mat33d(_matrix(intrinsics, 3, "intrinsics"))
    needs_grad = any(a.requires_grad for a in arrays)
    out_tsdf = wp.empty_like(tsdf, requires_grad=needs_grad)
    out_weights = wp.empty_like(weights, requires_grad=needs_grad)
    out_features = None
    kernel = _integrate
    if features is not None:
        kernel = _with_features[features.dtype]
        feature_grad = features.dtype == wp.float32 and (
            features.requires_grad
            or feature_image.requires_grad
            or weights.requires_grad
            or (pixel_weights is not None and pixel_weights.requires_grad)
        )
        out_features = wp.empty(features.shape, features.dtype, device=device, requires_grad=feature_grad)
    if int(grid.active_count):
        wp.launch(
            kernel,
            len(grid.leaf_coords) * 512,
            [
                grid,
                tsdf,
                weights,
                depth,
                pixel_weights,
                pixel_weights is not None,
                transform,
                projection,
                truncation,
                features,
                feature_image,
            ],
            [out_tsdf, out_weights, out_features],
            device=device,
        )
    if features is None:
        return out_tsdf, out_weights
    return out_tsdf, out_weights, out_features
