# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Measure sign completion and validation of a resident toroidal band."""

import numpy as np
import warp as wp

import warp_spvol as sv


class SignedFloodFill:
    params = (["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ["layout", "device"]

    def setup(self, layout, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        leaves = np.indices((12, 12, 6), np.int32).reshape(3, -1).T - [6, 6, 3]
        local = np.indices((8, 8, 8), np.int32).reshape(3, -1).T
        x, y, z = (leaves[:, None, :] * 8 + local).T
        phi = (np.hypot(np.hypot(x, y) - 28.5, z) - 12.25).T.astype(np.float32)
        band = np.abs(phi) < 1.5
        keep = band.any(axis=1)
        grid = sv.build_grid(
            wp.array(leaves[keep], wp.vec3i, device=device), wp.array(band[keep].ravel(), device=device), layout
        )
        self.field = sv.value_field(grid, wp.array(phi[keep].ravel(), device=device), 1.5)
        if sv.signed_flood_fill(self.field).grid.active_count != int(band.sum()):
            raise RuntimeError("flood fill changed active topology")

    def time_fill(self, layout, device):
        sv.signed_flood_fill(self.field)
        wp.synchronize_device(device)
