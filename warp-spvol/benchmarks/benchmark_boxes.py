# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time footprint containment and intersection on a perforated ball and four Stanford scans."""

import importlib
import os
from pathlib import Path

import numpy as np
import warp as wp

import warp_spvol as sv


def _make_query(sites, centers, pad, implementation, mode, device):
    coords = wp.array(sites, wp.vec3i, device=device)
    centers = wp.array(centers, wp.vec3d, device=device)
    if implementation == "fvdb":
        try:
            fvdb = importlib.import_module("fvdb")
        except ModuleNotFoundError as error:
            if error.name != "fvdb":
                raise
            raise NotImplementedError("install fVDB for native box queries") from error
        wp.synchronize_device(device)
        grid = fvdb.Grid.from_ijk(wp.to_torch(coords), voxel_size=1.0, origin=0.0)
        centers = wp.to_torch(centers)
        query = grid.cubes_intersect_grid if mode == "any" else grid.cubes_in_grid
        return lambda: query(centers, -pad, pad)
    grid = sv.build_from_voxels(coords, layout=implementation)
    return lambda: sv.query_boxes(grid, centers, -pad, pad, mode=mode)


class BoxQueries:
    params = (["tree", "hash", "fvdb"], ["any", "all"], [0.0, 2.5])
    param_names = ("implementation", "mode", "half_width")

    def setup(self, implementation, mode, half_width):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        sites = np.indices((41, 41, 41), np.int32).reshape(3, -1).T - 20
        present = (np.sum(sites * sites, axis=1) <= 17**2) & ((sites[:, 0] ** 2 + sites[:, 2] ** 2) > 6**2)
        centers = np.random.default_rng(51).uniform(-19, 19, size=(8192, 3))
        centers = np.vstack((centers, [[0, 0, 0], [10, 0, 0]]))
        self.query = _make_query(sites[present], centers, half_width, implementation, mode, self.device)
        np.testing.assert_array_equal(self.query().to("cpu").numpy()[-2:], [False, True])

    def time_query(self, implementation, mode, half_width):
        self.query()
        wp.synchronize_device(self.device)


class ScanBoxQueries:
    """Probe 9x9x9 footprints at every lattice site in the middle of each scan."""

    params = (["armadillo", "buddha", "bunny", "dragon"], ["tree", "hash", "fvdb"], ["any", "all"])
    param_names = ("scan", "implementation", "mode")

    def setup(self, scan, implementation, mode):
        root = os.environ.get("SPVOL_STUDY_DATA")
        if not root:
            raise NotImplementedError("set SPVOL_STUDY_DATA to use the archived scans")
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        with np.load(Path(root) / "scans" / f"{scan}-256.npz") as data:
            n = int(data["n"])
            side = n // 8
            signs = data["signs"].reshape((side,) * 3) < 0
            blocks = np.broadcast_to(signs[..., None, None, None], (*signs.shape, 8, 8, 8)).copy()
            blocks[tuple((data["coords"] + side // 2).T)] = (data["values"] < 0).reshape(-1, 8, 8, 8)
            solid = blocks.transpose(0, 3, 1, 4, 2, 5).reshape((n,) * 3)
        slices = np.flatnonzero(np.any(solid, axis=(0, 1)))
        z = (int(slices[0]) + int(slices[-1])) // 2
        xy = np.indices((n, n)).reshape(2, -1).T
        centers = np.column_stack((xy, np.full(n * n, z))) - n // 2
        sites = np.argwhere(solid).astype(np.int32) - n // 2
        self.query = _make_query(sites, centers, 4, implementation, mode, self.device)
        # Independent dense reference. A summed-area image counts the intersection
        # of each footprint with the solid over the nine participating z slices.
        plane = solid[:, :, max(0, z - 4) : z + 5].sum(axis=2, dtype=np.int32)
        s = np.pad(plane, 5).cumsum(0).cumsum(1)
        x, y = xy.T
        counts = s[x + 9, y + 9] + s[x, y] - s[x + 9, y] - s[x, y + 9]
        np.testing.assert_array_equal(self.query().to("cpu").numpy(), counts > 0 if mode == "any" else counts == 9**3)

    def time_query(self, scan, implementation, mode):
        self.query()
        wp.synchronize_device(self.device)
