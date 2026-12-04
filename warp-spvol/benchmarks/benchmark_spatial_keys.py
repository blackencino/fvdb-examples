# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time generation of rank-aligned spatial keys on a sparse, disconnected grid."""

import importlib
import os

import numpy as np
import warp as wp

import warp_spvol as sv


class SpatialKeys:
    params = (["tree", "hash", "fvdb"], ["morton", "hilbert"], ["xyz", "zyx"])
    param_names = ["implementation", "curve", "axis_order"]

    def setup(self, implementation, curve, axis_order):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        xyz = np.indices((48, 32, 32), dtype=np.int32).reshape(3, -1).T
        xyz = xyz[xyz.sum(1) % 5 == 0] - np.int32([71, 11, 19])
        xyz = np.vstack((xyz, xyz + np.int32([2**20 + 2, 2**19 + 9, 37])))
        if implementation == "fvdb":
            try:
                fvdb = importlib.import_module("fvdb")
            except ModuleNotFoundError as error:
                if error.name != "fvdb":
                    raise
                raise NotImplementedError("install fVDB to time the native curve encoder") from error
            torch = importlib.import_module("torch")
            grid = fvdb.Grid.from_ijk(torch.as_tensor(xyz, device=self.device.alias))
            name = curve if axis_order == "xyz" else curve + "_zyx"
            self.run = lambda: getattr(grid, name)
            coords = grid.ijk.cpu().numpy()
        else:
            grid = sv.build_from_voxels(wp.array(xyz, wp.vec3i, device=self.device), implementation)
            self.run = lambda: sv.spatial_keys(grid, curve, axis_order=axis_order)
            coords = sv.active_voxels(grid).numpy()
        self.coordinate_order = np.lexsort(coords.T[::-1])
        keys = self.run().to("cpu").numpy()
        np.testing.assert_equal(len(np.unique(keys)), len(xyz))

    def time_keys(self, implementation, curve, axis_order):
        self.run()
        wp.synchronize_device(self.device)
