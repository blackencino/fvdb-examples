# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Label two disconnected nested solid surfaces on a resident grid."""

import os

import numpy as np
import warp as wp

import warp_spvol as sv


class ConnectedComponents:
    params = ["tree", "hash"]
    param_names = ["layout"]

    def setup(self, layout):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        points = np.indices((81, 81, 81), dtype=np.int32).reshape(3, -1).T - 40
        radius = np.sqrt(np.square(points).sum(axis=1))
        sites = points[(np.abs(radius - 32) < 1.5) | (np.abs(radius - 17) < 1.5)]
        self.grid = sv.build_from_voxels(wp.array(sites, wp.vec3i, device=self.device), layout)
        labels, count = sv.connected_components(self.grid)
        if count != 2 or len(labels) != len(sites):
            raise RuntimeError("the two disjoint surface bands must each have one component")
        wp.synchronize_device(self.device)

    def time_label(self, layout):
        sv.connected_components(self.grid)
        wp.synchronize_device(self.device)
