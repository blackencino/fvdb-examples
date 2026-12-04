# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time resident RGB and learned feature fusion using one projection per voxel."""

import numpy as np
import warp as wp

from warp_spvol import integrate_tsdf

from . import benchmark_tsdf


class ResidentFeatureTSDF:
    params = ([3, 16], ["cpu", "cuda:0"])
    param_names = ["channels", "device"]

    def setup(self, channels, device):
        self.resident = benchmark_tsdf.ResidentTSDF()
        self.resident.setup("tree", device)
        n = self.resident.grid.active_count
        y, x, c = np.indices((*self.resident.depth.shape, channels))
        self.image = wp.array(((x + 3 * y + c) % 53).astype(np.float32), device=device)
        rows = (np.arange(n)[:, None] % 7 + np.arange(channels)[None, :]).astype(np.float32)
        self.features = wp.array(rows, device=device)
        self.integrate()
        wp.synchronize_device(device)

    def integrate(self):
        s = self.resident
        return integrate_tsdf(
            s.grid,
            s.values,
            s.weights,
            s.depth,
            voxel_to_camera=s.voxel_to_camera,
            intrinsics=s.intrinsics,
            truncation=s.truncation,
            pixel_weights=s.confidence,
            features=self.features,
            feature_image=self.image,
        )

    def time_integrate(self, channels, device):
        self.integrate()
        wp.synchronize_device(device)
