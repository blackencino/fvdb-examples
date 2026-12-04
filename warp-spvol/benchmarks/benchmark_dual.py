# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time resident corner topology and per-voxel wireframes on a perforated shell."""

import importlib
import itertools
import os

import numpy as np
import warp as wp

import warp_spvol as sv


class DualGeometry:
    params = (["tree", "hash", "fvdb"], ["all_corners", "interior_corners", "wireframe"])
    param_names = ["implementation", "operation"]

    def setup(self, implementation, operation):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        x, y, z = np.indices((41, 41, 41), dtype=np.int32) - 20
        field = (np.abs(np.sqrt(x * x + y * y + z * z) - 15) <= 2.0) & (x * x + z * z > 16)
        points = wp.array(np.argwhere(field) - 20, wp.vec3i, device=self.device)
        if implementation == "fvdb":
            try:
                fvdb = importlib.import_module("fvdb")
            except ModuleNotFoundError as error:
                if error.name != "fvdb":
                    raise
                raise NotImplementedError("install fVDB for the native control") from error
            wp.synchronize_device(self.device)
            self.grid = fvdb.Grid.from_ijk(wp.to_torch(points))
        else:
            self.grid = sv.build_from_voxels(points, implementation)
        result = self._apply(implementation, operation)
        native = implementation == "fvdb"
        if operation == "wireframe":
            verts, edges = (a.cpu().numpy() if native else a.numpy() for a in result)
            sites = self.grid.ijk.cpu().numpy() if native else sv.active_voxels(self.grid).numpy()
            corners = np.array(list(itertools.product((-0.5, 0.5), repeat=3)))
            np.testing.assert_array_equal(verts.reshape(-1, 8, 3), sites[:, None, :] + corners)
            local = np.sort(edges.reshape(-1, 12, 2) - 8 * np.arange(len(sites))[:, None, None], axis=2)
            codes = np.sort(8 * local[:, :, 0] + local[:, :, 1], axis=1)
            cube = [8 * a + b for a in range(8) for b in range(a + 1, 8) if a ^ b in (1, 2, 4)]
            np.testing.assert_array_equal(codes, np.broadcast_to(cube, codes.shape))
        else:
            interior = operation == "interior_corners"
            xyz = result.ijk.cpu().numpy() if native else sv.active_voxels(result).numpy()
            # fVDB 0.6 labels its fully occupied 2^3 stencils by the lowest
            # incident center. In our shared corner numbering that label is c-1.
            if native and interior:
                xyz = xyz + 1
            counts = np.zeros((42, 42, 42), np.uint8)
            for step in itertools.product((0, 1), repeat=3):
                counts[tuple(slice(s, s + 41) for s in step)] += field
            expected = np.argwhere(counts == 8 if interior else counts > 0) - 20
            np.testing.assert_array_equal(xyz[np.lexsort(xyz.T[::-1])], expected)
        wp.synchronize_device(self.device)

    def _apply(self, implementation, operation):
        if operation == "wireframe":
            return (
                self.grid.edge_network(return_voxel_coordinates=True)
                if implementation == "fvdb"
                else sv.edge_network(self.grid)
            )
        interior = operation == "interior_corners"
        if implementation == "fvdb":
            return self.grid.dual_grid(exclude_border=interior)
        return sv.dual_grid(self.grid, exclude_border=interior)

    def time_build(self, implementation, operation):
        self._apply(implementation, operation)
        wp.synchronize_device(self.device)
