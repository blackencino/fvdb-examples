# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time a projective TSDF update on resident topology and sidecars."""

import numpy as np
import warp as wp

from warp_spvol import build_blocks, integrate_tsdf


class ResidentTSDF:
    params = (["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ["layout", "device"]

    def setup(self, layout, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        leaves = np.indices((6, 6, 4), dtype=np.int32).reshape(3, -1).T - [3, 3, 0]
        self.grid = build_blocks(wp.array(leaves, wp.vec3i, device=device), layout)
        self.points = (leaves[:, None, :] * 8 + np.indices((8, 8, 8)).reshape(3, -1).T).reshape(-1, 3)
        self.voxel_size = 1 / 32
        self.voxel_to_camera = np.diag([self.voxel_size] * 3 + [1.0])
        self.voxel_to_camera[2, 3] = 1.0
        self.intrinsics = np.array([[32, 0, 12.345703125], [0, 32, 11.279296875], [0, 0, 1]])
        self.truncation = 2 * self.voxel_size
        y, x = np.indices((24, 24), dtype=np.float32)
        depth = 1.5 + (x - y) / 512
        confidence = 1 + (x + 2 * y) / 32
        confidence[[0, -1], :] = 0
        confidence[:, [0, -1]] = 0
        self.depth = wp.array(depth, float, device=device)
        self.confidence = wp.array(confidence, float, device=device)
        self.values = wp.full(int(self.grid.active_count), 0.125, device=device)
        self.weights = wp.full(int(self.grid.active_count), 1.25, device=device)

        camera = self.points * self.voxel_size + self.voxel_to_camera[:3, 3]
        image = camera @ self.intrinsics.T
        u, v = np.floor(image[:, :2] / image[:, 2:]).astype(int).T
        visible = (u >= 0) & (u < 24) & (v >= 0) & (v < 24)
        confidence = np.where(visible, confidence[v.clip(0, 23), u.clip(0, 23)], 0)
        distance = (depth[v.clip(0, 23), u.clip(0, 23)] - camera[:, 2]) / self.truncation
        confidence[distance <= -1] = 0
        self.expected_weights = 1.25 + confidence
        self.expected_values = (0.125 * 1.25 + confidence * np.minimum(distance, 1)) / self.expected_weights
        values, weights = self.integrate()
        np.testing.assert_allclose(values.numpy(), self.expected_values, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(weights.numpy(), self.expected_weights, rtol=0, atol=0)

    def integrate(self):
        return integrate_tsdf(
            self.grid,
            self.values,
            self.weights,
            self.depth,
            voxel_to_camera=self.voxel_to_camera,
            intrinsics=self.intrinsics,
            truncation=self.truncation,
            pixel_weights=self.confidence,
        )

    def time_integrate(self, layout, device):
        self.integrate()
        wp.synchronize_device(device)
