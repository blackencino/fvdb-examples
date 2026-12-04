# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Measure topology changes and feature transfer on a shell and a solid voxel grid."""

import importlib
import os

import numpy as np
import warp as wp

import warp_spvol as sv


class FullBlockResampling:
    params = ["tree", "hash"]
    param_names = ["layout"]

    def setup(self, layout):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        leaves = np.indices((32,) * 3, dtype=np.int32).reshape(3, -1).T
        self.grid = sv.build_blocks(wp.array(leaves, wp.vec3i, device=self.device), layout)
        if sv.coarsen_grid(self.grid).active_count != 128**3 or sv.refine_grid(self.grid).active_count != 512**3:
            raise RuntimeError("incorrect full-block output population")
        wp.synchronize_device(self.device)

    def time_coarsen(self, layout):
        sv.coarsen_grid(self.grid)
        wp.synchronize_device(self.device)

    def time_refine(self, layout):
        sv.refine_grid(self.grid)
        wp.synchronize_device(self.device)


class GridResampling:
    params = ["tree", "hash", "fvdb"]
    param_names = ["implementation"]

    def setup(self, implementation):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        pts = np.indices((65,) * 3, dtype=np.int32).reshape(3, -1).T - 32
        pts = pts[np.abs(np.linalg.norm(pts, axis=1) - 26.0) <= 1.2]
        expected, inverse = np.unique(pts // 2, axis=0, return_inverse=True)
        self.native = implementation == "fvdb"
        fine_coords = wp.array(pts, wp.vec3i, device=self.device)
        if self.native:
            try:
                fvdb = importlib.import_module("fvdb")
            except ModuleNotFoundError as error:
                if error.name != "fvdb":
                    raise
                raise NotImplementedError("install fVDB for the native control") from error
            wp.synchronize_device(self.device)
            self.fine = fvdb.Grid.from_ijk(wp.to_torch(fine_coords))
        else:
            self.fine = sv.build_from_voxels(fine_coords, implementation)
        self.coarse = self._coarsen()
        fine, coarse = self._coords(self.fine), self._coords(self.coarse)
        order = np.lexsort(coarse.T[::-1])
        np.testing.assert_array_equal(coarse[order], expected)
        offsets = np.indices((2,) * 3, dtype=np.int32).reshape(3, -1).T
        children = (expected[:, None] * 2 + offsets).reshape(-1, 3)
        refined = self._coords(self._refine())
        np.testing.assert_array_equal(refined[np.lexsort(refined.T[::-1])], children[np.lexsort(children.T[::-1])])

        def signal(p):
            return (p[:, 0] + p[:, 1] * 0.25 - p[:, 2] * 0.5).astype(np.float32)

        self.fine_data = wp.array(signal(fine), device=self.device)
        self.coarse_data = wp.array(signal(coarse), device=self.device)
        if self.native:
            wp.synchronize_device(self.device)
            self.fine_data = wp.to_torch(self.fine_data)[:, None]
            self.coarse_data = wp.to_torch(self.coarse_data)[:, None]
        else:
            self.fine_index = sv.index_map(self.fine, 0)
            self.coarse_index = sv.index_map(self.coarse, 0)
        expected_pool = np.bincount(inverse, weights=signal(pts)) / 8
        np.testing.assert_array_equal(self._read(self._pool())[order], expected_pool)
        expected_max = np.full(len(expected), -np.inf, dtype=np.float32)
        np.maximum.at(expected_max, inverse, signal(pts))
        np.testing.assert_array_equal(self._read(self._max_pool())[order], expected_max)
        np.testing.assert_array_equal(self._read(self._inject()), signal(fine // 2))
        wp.synchronize_device(self.device)

    def _coords(self, grid):
        return grid.ijk.cpu().numpy() if self.native else sv.active_voxels(grid).numpy()

    def _read(self, array):
        return (array.cpu().numpy() if self.native else array.numpy()).reshape(-1)

    def _coarsen(self, factor=2):
        return self.fine.coarsened_grid(factor) if self.native else sv.coarsen_grid(self.fine, factor)

    def _refine(self, factor=2):
        return self.coarse.refined_grid(factor) if self.native else sv.refine_grid(self.coarse, factor)

    def _pool(self, factor=2, stride=0):
        if self.native:
            return self.fine.avg_pool(factor, self.fine_data, stride=stride, coarse_grid=self.coarse)[0]
        return sv.pool_features(self.fine_index, self.fine_data, self.coarse, factor, stride=stride)

    def _max_pool(self, factor=2, stride=0):
        if self.native:
            return self.fine.max_pool(factor, self.fine_data, stride=stride, coarse_grid=self.coarse)[0]
        return sv.pool_features(self.fine_index, self.fine_data, self.coarse, factor, stride=stride, reduction="max")

    def _inject(self):
        if self.native:
            return self.coarse.refine(2, self.coarse_data, refined=self.fine)[0]
        return sv.inject_features(self.coarse_index, self.coarse_data, self.fine, 2)

    def time_coarsen_anisotropic(self, implementation):
        self._coarsen((3, 2, 1))
        wp.synchronize_device(self.device)

    def time_refine_anisotropic(self, implementation):
        self._refine((3, 2, 1))
        wp.synchronize_device(self.device)

    def time_coarsen(self, implementation):
        self._coarsen()
        wp.synchronize_device(self.device)

    def time_refine(self, implementation):
        self._refine()
        wp.synchronize_device(self.device)

    def time_pool(self, implementation):
        self._pool()
        wp.synchronize_device(self.device)

    def time_max_pool(self, implementation):
        self._max_pool()
        wp.synchronize_device(self.device)

    def time_overlapping_mean(self, implementation):
        self._pool((4, 3, 2), (2, 2, 1))
        wp.synchronize_device(self.device)

    def time_overlapping_max(self, implementation):
        self._max_pool((4, 3, 2), (2, 2, 1))
        wp.synchronize_device(self.device)

    def time_inject(self, implementation):
        self._inject()
        wp.synchronize_device(self.device)
