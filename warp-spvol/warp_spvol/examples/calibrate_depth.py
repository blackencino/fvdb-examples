# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Fit a pinhole depth sensor's additive bias using an extracted mesh of a calibration sphere."""

import argparse
from pathlib import Path

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol.examples._mesh_io import write_obj


@wp.kernel
def _correct(image: wp.array2d[float], offset: wp.array[float], result: wp.array2d[float]):
    i, j = wp.tid()
    result[i, j] = wp.where(image[i, j] > 0.0, image[i, j] + offset[0], 0.0)


@wp.kernel
def _known(weights: wp.array[float], keep: wp.array[bool]):
    i = wp.tid()
    keep[i] = weights[i] > 0.0


@wp.kernel
def _map_view(points: wp.array[wp.vec3i], grid: sv.Grid, ranks: wp.array[int], count: wp.array[int]):
    i = wp.tid()
    dst = sv.voxel_index(grid, points[i])
    ranks[i] = dst
    wp.atomic_add(count, dst, 1)


@wp.kernel
def _add_view(ranks: wp.array[int], samples: wp.array[float], count: wp.array[int], mean: wp.array[float]):
    i = wp.tid()
    rank = ranks[i]
    wp.atomic_add(mean, rank, samples[i] / float(count[rank]))


@wp.kernel
def _surface_loss(vertices: wp.array[wp.vec3], center: wp.vec3d, radius: wp.float64, loss: wp.array[wp.float64]):
    error = wp.length(wp.vec3d(vertices[wp.tid()]) - center) - radius
    wp.atomic_add(loss, 0, error * error / wp.float64(2 * vertices.shape[0]))


class SphereScan:
    """Fourteen calibrated views in voxel units. Allocate the masked grid from measured depth."""

    def __init__(self, device="cpu", layout="tree", bias=0.22):
        self.center = np.array([0.183, -0.271, 0.347])
        self.radius = 6.287
        distance = 50.0
        size, focal = 128, 400.0
        self.intrinsics = np.array([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]])
        self.poses = []
        corners = (2 * np.indices((2, 2, 2)).reshape(3, -1).T - 1) / np.sqrt(3)
        for axis in np.vstack((np.eye(3), -np.eye(3), corners)):
            up = np.array([0, 1, 0]) if axis[2] else np.array([0, 0, 1])
            right = np.cross(up, axis)
            right /= np.linalg.norm(right)
            rotation = np.stack([right, np.cross(axis, right), axis])
            pose = np.eye(4)
            pose[:3, :3] = rotation
            pose[:3, 3] = -rotation @ (self.center - distance * axis)
            self.poses.append(pose)

        # Every camera looks at the center from the same distance, so this
        # analytic pinhole image is shared by the distinct camera poses.
        rows, cols = np.indices((size, size)) + 0.5
        norm2 = 1 + ((cols - size / 2) / focal) ** 2 + ((rows - size / 2) / focal) ** 2
        disc = distance**2 - norm2 * (distance**2 - self.radius**2)
        depth = (distance - np.sqrt(np.maximum(disc, 0))) / norm2
        # Discard grazing returns, as a real depth sensor can at a silhouette.
        valid = disc > (0.50 * self.radius) ** 2 * norm2
        self.depth = wp.array(np.where(valid, depth + bias, 0).astype(np.float32), device=device)
        self.truncation = 3.25
        # Determine observation membership at the smallest admissible correction.
        # Increasing the depth cannot invalidate an accepted projected voxel. Keep
        # these masks fixed for the calibration solve, including late iterations.
        self.min_correction = -0.40
        low_depth = wp.empty_like(self.depth)
        minimum = wp.array([self.min_correction], float, device=device)
        wp.launch(_correct, low_depth.shape, [self.depth, minimum], [low_depth], device=device)
        # depth_band unprojects integer pixel centers. Our measurements are at
        # (column + 0.5, row + 0.5) in integrate_tsdf's floor-based screen space.
        pixel_centers = self.intrinsics.copy()
        pixel_centers[:2, 2] -= 0.5
        views = []
        for pose in self.poses:
            band = sv.depth_band(
                low_depth, voxel_to_camera=pose, intrinsics=pixel_centers, truncation=self.truncation, layout=layout
            )
            zeros = wp.zeros(band.active_count, float, device=device)
            _, seen = self._observe(band, zeros, low_depth, pose)
            keep = wp.empty(band.active_count, bool, device=device)
            wp.launch(_known, len(keep), [seen], [keep], device=device)
            views.append(sv.prune_topology(band, keep))
        self.grid = views[0]
        for view in views[1:]:
            self.grid = sv.combine_topology(self.grid, view, "union")
        self.count = wp.zeros(self.grid.active_count, int, device=device)
        self.views = []
        for pose, view in zip(self.poses, views, strict=True):
            ranks = wp.empty(view.active_count, int, device=device)
            wp.launch(_map_view, len(ranks), [sv.active_voxels(view), self.grid], [ranks, self.count], device=device)
            self.views.append((pose, view, ranks, wp.zeros(view.active_count, float, device=device)))

    def _observe(self, grid, zeros, depth, pose):
        return sv.integrate_tsdf(
            grid, zeros, zeros, depth, voxel_to_camera=pose, intrinsics=self.intrinsics, truncation=self.truncation
        )

    def reconstruct(self, correction):
        """Reconstruct with frozen observation masks for a correction at or above min_correction."""
        device = correction.device
        needs_grad = correction.requires_grad or self.depth.requires_grad
        depth = wp.empty_like(self.depth, requires_grad=needs_grad)
        wp.launch(_correct, depth.shape, [self.depth, correction], [depth], device=device)
        samples = wp.zeros(self.grid.active_count, float, device=device, requires_grad=needs_grad)
        for pose, view, ranks, zeros in self.views:
            observed, _ = self._observe(view, zeros, depth, pose)
            wp.launch(_add_view, view.active_count, [ranks, observed, self.count], [samples], device=device)
        vertices, faces, keys = sv.marching_cubes(self.grid, samples)
        loss = wp.zeros(1, wp.float64, device=device, requires_grad=needs_grad)
        wp.launch(_surface_loss, len(vertices), [vertices, wp.vec3d(self.center), self.radius], [loss], device=device)
        return loss, vertices, faces, keys


def fit(scan):
    """Return the calibration history and recovered surface for the synthetic depth scan."""
    device = scan.depth.device
    correction = 0.0
    history = []
    for _ in range(7):
        parameter = wp.array([correction], float, device=device, requires_grad=True)
        with wp.Tape() as tape:
            loss, vertices, faces, _keys = scan.reconstruct(parameter)
        tape.backward(loss=loss)
        value, derivative = float(loss.numpy()[0]), float(parameter.grad.numpy()[0])
        history.append((correction, value, derivative))
        correction = max(scan.min_correction, correction - 1.4 * derivative)
    return history, vertices, faces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--layout", choices=("tree", "hash"), default="tree")
    parser.add_argument("--obj", type=Path, help="write the fitted triangle mesh")
    args = parser.parse_args()
    history, vertices, faces = fit(SphereScan(args.device, args.layout))
    print(" depth correction       surface loss        gradient")
    for correction, loss, derivative in history:
        print(f"{correction:17.6f} {loss:18.8f} {derivative:16.7f}")
    if args.obj:
        write_obj(args.obj, vertices.numpy(), faces.numpy())


if __name__ == "__main__":
    main()
