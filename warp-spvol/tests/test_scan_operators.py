# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Compare editing operators to resident study checkpoints on detailed surfaces."""

import os
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import warp_spvol as sv


@unittest.skipUnless(os.environ.get("SPVOL_STUDY_DATA"), "set SPVOL_STUDY_DATA for the saved field checkpoints")
class TestDetailedOperators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["SPVOL_STUDY_DATA"]) / "scans"
        cls.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)

    def field(self, path, layout):
        with np.load(path) as data:
            side = int(data["n"]) // 8
            coords = wp.array(data["coords"], wp.vec3i, device=self.device)
            phi = wp.array(data["values"].ravel(), float, device=self.device)
            signs = wp.array(data["signs"].astype(np.int8), device=self.device)
        return sv.value_field(
            sv.build_blocks(coords, layout),
            phi,
            6,
            tile_signs=signs,
            tile_origin=(-side // 2,) * 3,
            tile_shape=(side,) * 3,
        )

    def test_scan_booleans_and_filters(self):
        for layout in ("tree", "hash"):
            for model, cutter in (("armadillo", "bunny"), ("bunny", "armadillo")):
                a = self.field(self.root / f"{model}-256.npz", layout)
                b = self.field(self.root / f"{cutter}-256.npz", layout)
                # The study applied a +27 degree Y rotation then a non-lattice translation to the cutter.
                translation = wp.vec3(0.18 * 256 + 0.37, 0.035 * 256 + 0.13, 0.095 * 256 + 0.29)
                rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), np.deg2rad(27.0).item())
                target_to_b = wp.transform_inverse(wp.transform(translation, rotation))
                for name, op in (("csg", "difference"), ("dilated", "dilate"), ("opened", "open")):
                    with self.subTest(layout=layout, model=model, operation=op):
                        with np.load(self.root / "outputs" / f"{model}-256-{name}.npz") as reference:
                            grid = sv.build_blocks(wp.array(reference["coords"], wp.vec3i, device=self.device), layout)
                            expected = reference["values"].ravel()
                        if name == "csg":
                            out = sv.csg(a, b, grid, op, target_to_b=target_to_b)
                            np.testing.assert_allclose(out.numpy(), expected, rtol=0, atol=4e-5)
                        else:
                            out = sv.morphology(a, op, radius=2, grid=grid)
                            np.testing.assert_array_equal(out.values.numpy(), expected)

    def test_volume_preserving_flow_checkpoint(self):
        for model in ("armadillo", "bunny"):
            expected = np.load(self.root / "outputs" / f"{model}-512-flow-0008.npy").ravel()
            for layout in ("tree", "hash"):
                with self.subTest(layout=layout, model=model):
                    field = self.field(self.root / f"{model}-512.npz", layout)
                    out = sv.mean_curvature_flow(field, 0.1, steps=8, half_width=5)
                    error = np.abs(out.values.numpy() - expected)
                    self.assertLess(np.sqrt(np.mean(error.astype(float) ** 2)), 1e-5)
                    self.assertLess(error.max(), 2e-4)
