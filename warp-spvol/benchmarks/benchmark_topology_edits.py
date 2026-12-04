# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time resident set algebra between two overlapping, signed-coordinate spherical bands."""

import importlib
import os

import numpy as np
import warp as wp

import warp_spvol as sv


class TopologyEdits:
    params = (["tree", "hash", "fvdb"], ["union", "intersection", "difference"])
    param_names = ["implementation", "operation"]

    def setup(self, implementation, operation):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        points = np.indices((81, 65, 65), dtype=np.int32).reshape(3, -1).T
        points -= [40, 32, 32]
        a, b = (np.abs(np.linalg.norm(points - [x, 0, 0], axis=1) - 25.0) <= 2.0 for x in (-9, 9))
        left, right = (wp.array(points[mask], wp.vec3i, device=self.device) for mask in (a, b))
        if implementation == "fvdb":
            try:
                fvdb = importlib.import_module("fvdb")
            except ModuleNotFoundError as error:
                if error.name != "fvdb":
                    raise
                raise NotImplementedError("install fVDB for the native control") from error
            wp.synchronize_device(self.device)
            self.left, self.right = (fvdb.Grid.from_ijk(wp.to_torch(p)) for p in (left, right))
        else:
            self.left, self.right = (sv.build_from_voxels(p, implementation) for p in (left, right))

        result = self._combine(implementation, operation)
        coords = result.ijk.cpu().numpy() if implementation == "fvdb" else sv.active_voxels(result).numpy()
        expected = points[{"union": a | b, "intersection": a & b, "difference": a & ~b}[operation]]
        np.testing.assert_array_equal(coords[np.lexsort(coords.T[::-1])], expected)
        wp.synchronize_device(self.device)

    def _combine(self, implementation, operation):
        if implementation != "fvdb":
            return sv.combine_topology(self.left, self.right, operation)
        if operation == "union":
            return self.left.merged_grid(self.right)
        # fVDB exposes the other two operations via membership and compact-rank pruning.
        inside = self.right.ijk_to_index(self.left.ijk) >= 0
        return self.left.pruned_grid(inside if operation == "intersection" else ~inside)

    def time_combine(self, implementation, operation):
        self._combine(implementation, operation)
        wp.synchronize_device(self.device)
