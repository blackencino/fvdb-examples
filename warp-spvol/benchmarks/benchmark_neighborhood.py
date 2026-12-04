# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Gather resident voxel neighborhoods for explicit query centers."""

import importlib
import importlib.util
import os

import numpy as np
import warp as wp

import warp_spvol as sv


class VoxelNeighborhood:
    params = (["tree", "hash", "fvdb"], [0, 1])
    param_names = ("layout", "bitshift")

    def setup(self, layout, bitshift):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        rng = np.random.default_rng(1358)
        pts = np.indices((40, 40, 40), dtype=np.int32).reshape(3, -1).T - 20
        source = pts[rng.random(len(pts)) < 0.3]
        centers = rng.integers(-11, 12, size=(16384, 3), dtype=np.int32)
        if layout == "fvdb":
            if not importlib.util.find_spec("fvdb"):
                raise NotImplementedError
            fvdb = importlib.import_module("fvdb")
            torch = importlib.import_module("torch")

            self.grid = fvdb.Grid.from_ijk(torch.as_tensor(source, device=str(self.device)).contiguous())
            self.centers = torch.as_tensor(centers, device=str(self.device))
            self.rank = lambda: self.grid.neighbor_indexes(self.centers, 1, bitshift)
            ranked = self.grid.ijk.cpu().numpy()
            actual = self.rank().cpu().numpy()
        else:
            self.grid = sv.build_from_voxels(wp.array(source, wp.vec3i, device=self.device), layout)
            self.centers = wp.array(centers, wp.vec3i, device=self.device)
            self.rank = lambda: sv.neighbor_ranks(self.grid, self.centers, stride=2**bitshift)
            ranked = sv.active_voxels(self.grid).numpy()
            actual = self.rank().numpy()
        lookup = {tuple(p): i for i, p in enumerate(ranked)}
        offsets = np.indices((3, 3, 3)).reshape(3, -1).T - 1
        check = np.arange(0, len(centers), 37)
        np.testing.assert_array_equal(
            actual.reshape(len(centers), 27)[check],
            [[lookup.get(tuple(p), -1) for p in c * (2**bitshift) + offsets] for c in centers[check]],
        )

    def time_query(self, layout, bitshift):
        self.rank()
        wp.synchronize_device(self.device)
