# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Compare resident binary morphology on a perforated spherical shell."""

import importlib
import itertools
import os

import numpy as np
import warp as wp

import warp_spvol as sv


class ActiveMorphology:
    params = (["tree", "hash", "fvdb"], ["dilate", "erode"], [6, 18, 26], [1, 2])
    param_names = ["implementation", "operation", "neighbors", "radius"]

    def setup(self, implementation, operation, neighbors, radius):
        if implementation == "fvdb" and (operation != "dilate" or neighbors != 26):
            raise NotImplementedError("fVDB exposes 26-connected topology dilation")
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        extent = 32
        coords = np.indices((extent * 2 + 1,) * 3, dtype=np.int32) - extent
        x, y, z = coords
        field = (np.abs(np.sqrt(x * x + y * y + z * z) - 22) <= 3.5) & (x * x + z * z > 25)
        coords = np.moveaxis(coords, 0, -1)
        points = wp.array(coords[field], wp.vec3i, device=self.device)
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

        expected = field.copy()
        order = {6: 1, 18: 2, 26: 3}[neighbors]
        stencil = [d for d in itertools.product(range(-1, 2), repeat=3) if sum(map(abs, d)) <= order]
        # The zero exterior is wider than the largest tested radius, so wrapping cannot reach the shell.
        for _ in range(radius):
            source = expected
            expected = source.copy()
            for d in stencil:
                shifted = np.roll(source, d, axis=(0, 1, 2))
                if operation == "dilate":
                    expected |= shifted
                else:
                    expected &= shifted
        result = self._apply(implementation, operation, neighbors, radius)
        actual = result.ijk.cpu().numpy() if implementation == "fvdb" else sv.active_voxels(result).numpy()
        np.testing.assert_array_equal(actual[np.lexsort(actual.T[::-1])], coords[expected])
        wp.synchronize_device(self.device)

    def _apply(self, implementation, operation, neighbors, radius):
        if implementation == "fvdb":
            return self.grid.dilated_grid(radius)
        func = sv.dilate_topology if operation == "dilate" else sv.erode_topology
        return func(self.grid, radius=radius, neighbors=neighbors)

    def time_edit(self, implementation, operation, neighbors, radius):
        self._apply(implementation, operation, neighbors, radius)
        wp.synchronize_device(self.device)
