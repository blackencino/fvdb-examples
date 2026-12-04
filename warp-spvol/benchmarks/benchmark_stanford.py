# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time resident field operations on complete Stanford scan blocks."""

import os
from pathlib import Path

import numpy as np
import warp as wp

import warp_spvol as sv


class ScanEditing:
    params = (
        ["armadillo", "buddha", "bunny", "dragon"],
        ["tree", "hash"],
        ["open", "ball-dilate", "volume-preserving-flow"],
    )
    param_names = ["scan", "layout", "operation"]
    number = 1
    timeout = 180

    def setup(self, scan, layout, operation):
        root = os.environ.get("SPVOL_STUDY_DATA")
        if not root:
            raise NotImplementedError("set SPVOL_STUDY_DATA for resident Stanford scan benchmarks")
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        with np.load(Path(root) / "scans" / f"{scan}-256.npz") as data:
            side = int(data["n"]) // 8
            grid = sv.build_blocks(wp.array(data["coords"], wp.vec3i, device=self.device), layout)
            self.field = sv.value_field(
                grid,
                wp.array(data["values"].ravel(), float, device=self.device),
                6,
                tile_signs=wp.array(data["signs"], wp.int8, device=self.device),
                tile_origin=(-side // 2,) * 3,
                tile_shape=(side,) * 3,
            )
        reference = self.field.values.numpy()
        result = self._run(operation).values.numpy()
        if not np.isfinite(result).all() or np.array_equal(result, reference):
            raise ValueError("editing operation produced a nonfinite or unchanged output")

    def _run(self, operation):
        if operation == "volume-preserving-flow":
            return sv.mean_curvature_flow(self.field, 0.1, steps=8, half_width=5)
        if operation == "open":
            return sv.morphology(self.field, "open", radius=2)
        return sv.morphology(self.field, "dilate", radius=2, shape="ball")

    def time_edit(self, scan, layout, operation):
        self._run(operation)
        wp.synchronize_device(self.device)
