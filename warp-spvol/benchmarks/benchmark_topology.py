# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time resident topology construction with matched support and a duplicate point stream."""

import importlib
import os

import numpy as np
import warp as wp

import warp_spvol as sv


class TopologyConstruction:
    params = (["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ["layout", "device"]

    def setup(self, layout, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        # A shell of full candidate leaves, with a thinner, voxel-resolved active band.
        leaves = np.indices((16,) * 3, dtype=np.int32).reshape(3, -1).T - 8
        radius = 38.0
        leaves = leaves[np.abs(np.linalg.norm(leaves * 8 + 3.5, axis=1) - radius) <= 8]
        slots = np.indices((8,) * 3, dtype=np.int32).reshape(3, -1).T
        points = (leaves[:, None] * 8 + slots).reshape(-1, 3)
        flags = np.abs(np.linalg.norm(points, axis=1) - radius) <= 1.5
        active = points[flags]
        duplicates = np.concatenate((active, active[::8]))
        np.random.default_rng(142).shuffle(duplicates)
        self.leaves = wp.array(leaves, wp.vec3i, device=device)
        self.mask = wp.array(flags, wp.bool, device=device)
        self.points = wp.array(duplicates, wp.vec3i, device=device)
        for make, args, count in (
            (sv.build_blocks, [self.leaves], len(flags)),
            (sv.build_grid, [self.leaves, self.mask], len(active)),
            (sv.build_from_voxels, [self.points], len(active)),
        ):
            if make(*args, layout=layout).active_count != count:
                raise ValueError("topology builder disagrees with the independent analytic activity mask")
        wp.synchronize_device(device)

    def time_full_leaves(self, layout, device):
        sv.build_blocks(self.leaves, layout)
        wp.synchronize_device(device)

    def time_masked_leaves(self, layout, device):
        sv.build_grid(self.leaves, self.mask, layout)
        wp.synchronize_device(device)

    def time_unordered_voxels(self, layout, device):
        sv.build_from_voxels(self.points, layout)
        wp.synchronize_device(device)


class BoxConstruction:
    params = (["unmasked", "strided_mask"], ["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ["selection", "layout", "device"]

    def setup(self, selection, layout, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        self.lo, self.hi = (-67, 15, -39), (60, 110, 40)
        dims = (128, 96, 80)
        self.mask = None
        count = int(np.prod(dims))
        if selection == "strided_mask":
            coords = np.indices(dims)
            band = np.abs(np.linalg.norm(coords - np.array([64, 48, 40])[:, None, None, None], axis=0) - 33) < 2
            self.mask = wp.array(np.repeat(band, 2, axis=1), device=device)[:, ::2, :]
            count = int(band.sum())
        g = sv.build_box(self.lo, self.hi, mask=self.mask, layout=layout, device=device)
        if g.active_count != count:
            raise ValueError("incorrect box voxel count")

    def time_build(self, selection, layout, device):
        sv.build_box(self.lo, self.hi, mask=self.mask, layout=layout, device=device)
        wp.synchronize_device(device)


class ActiveBounds:
    """Measure a tight resident bound, including reconstruction from Warp activity masks."""

    params = (["tree", "hash", "fvdb"], ["full", "masked"])
    param_names = ["implementation", "support"]

    def setup(self, implementation, support):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        leaves = np.indices((12, 8, 4), dtype=np.int32).reshape(3, -1).T - [7, 5, 3]
        local = np.indices((8, 8, 8), dtype=np.int32).reshape(3, -1).T
        coords = (8 * leaves[:, None] + local).reshape(-1, 3).astype(np.int32)
        mask = (coords[:, 0] > -49) & (coords[:, 1] < 13) & (coords.sum(1) % 29 == 11)
        points = coords if support == "full" else coords[mask]
        if implementation == "fvdb":
            try:
                fvdb = importlib.import_module("fvdb")
            except ModuleNotFoundError as error:
                if error.name != "fvdb":
                    raise
                raise NotImplementedError("install fVDB for native bounds") from error
            torch = importlib.import_module("torch")
            grid = fvdb.Grid.from_ijk(torch.as_tensor(np.ascontiguousarray(points), device=self.device.alias))
            self.run = lambda: grid.bbox
        else:
            blocks = wp.array(leaves, wp.vec3i, device=self.device)
            if support == "full":
                grid = sv.build_blocks(blocks, implementation)
            else:
                grid = sv.build_grid(blocks, wp.array(mask, device=self.device), implementation)
            self.run = lambda: sv.active_bounds(grid)
        np.testing.assert_array_equal(self.run().to("cpu").numpy(), [points.min(0), points.max(0)])

    def time_bounds(self, implementation, support):
        self.run()
        wp.synchronize_device(self.device)
