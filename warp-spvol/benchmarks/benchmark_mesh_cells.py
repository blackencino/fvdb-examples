# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time resident conservative occupancy of a triangulated corrugated sheet."""

import numpy as np
import warp as wp

import warp_spvol as sv


class MeshCellOccupancy:
    params = ["cpu", "cuda:0"]
    param_names = ["device"]

    def setup(self, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        x, y = np.indices((65, 65))
        xyz = np.stack([x + 0.125, y + 0.25, 4 * np.sin(x / 9) + 3 * np.cos(y / 7)], axis=-1)
        a = (x * 65 + y)[:-1, :-1].ravel()
        tri = np.concatenate([np.column_stack([a, a + 1, a + 65]), np.column_stack([a + 1, a + 66, a + 65])])
        self.vertices = wp.array(xyz.reshape(-1, 3), wp.vec3, device=device)
        self.triangles = wp.array(tri, wp.vec3i, device=device)
        out = sv.mesh_to_grid(self.vertices, self.triangles)
        if out.active_count < 65 * 65:
            raise RuntimeError("incomplete sheet coverage")

    def time_voxelize(self, device):
        sv.mesh_to_grid(self.vertices, self.triangles)
        wp.synchronize_device(device)
