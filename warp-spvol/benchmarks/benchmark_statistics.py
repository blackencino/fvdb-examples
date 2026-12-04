# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time grid, leaf and aligned parent reductions with dense and masked leaf blocks."""

import numpy as np
import warp as wp

import warp_spvol as sv


class ActiveFieldStatistics:
    param_names = ["occupancy", "device"]
    params = (["dense", "masked"], ["cpu", "cuda:0"])

    def setup(self, occupancy, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        coords = np.indices((32, 16, 8), dtype=np.int32).reshape(3, -1).T
        leaves = wp.array(coords, wp.vec3i, device=device)
        rng = np.random.default_rng(34)
        data = rng.normal(size=len(coords) * 512).astype(np.float32)
        if occupancy == "dense":
            grid = sv.build_blocks(leaves)
            active = data
        else:
            mask = rng.random(len(data)) < 0.1
            grid = sv.build_grid(leaves, wp.array(mask, device=device))
            active = data[mask]
        self.field = sv.value_field(grid, wp.array(data, device=device))
        stats = sv.field_statistics(self.field).numpy()[0]
        np.testing.assert_allclose(stats["variance"], active.astype(np.float64).var(), rtol=1e-12)
        if stats["count"] != len(active):
            raise ValueError("incorrect active voxel count")

    def time_reduce(self, occupancy, device):
        sv.field_statistics(self.field)
        wp.synchronize_device(device)

    def time_leaf_reduce(self, occupancy, device):
        sv.field_statistics(self.field, per_leaf=True)
        wp.synchronize_device(device)

    def time_lower_reduce(self, occupancy, device):
        sv.node_statistics(self.field, "lower")
        wp.synchronize_device(device)

    def time_upper_reduce(self, occupancy, device):
        sv.node_statistics(self.field, "upper")
        wp.synchronize_device(device)
