# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Compare single-cube cases against the installed native extractor."""

import importlib
import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

import warp_spvol as sv

from .benchmark_fvdb import UniformDualContour, check_mesh


class TestMaskedMeshingControl(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("fvdb") and wp.is_cuda_available(), "requires fVDB and CUDA")
    def test_uniform_dual_contour(self):
        if not hasattr(importlib.import_module("fvdb").Grid, "dual_contour"):
            self.skipTest("the installed fVDB Grid has no dual_contour method")
        with patch.dict(os.environ, {"SPVOL_DEVICE": "cuda:0"}):
            for implementation in ("tree", "hash", "fvdb"):
                with self.subTest(implementation=implementation):
                    UniformDualContour().setup(implementation)

    @unittest.skipUnless(importlib.util.find_spec("fvdb") and wp.is_cuda_available(), "requires fVDB and CUDA")
    def test_all_cube_cases(self):
        fvdb = importlib.import_module("fvdb")
        device = "cuda:0"
        corners = np.indices((2, 2, 2), dtype=np.int32).reshape(3, -1).T
        origins = np.zeros((256, 3), dtype=np.int32) - 1
        origins[:, 0] = 3 * (np.arange(256) // 16 - 8)
        origins[:, 1] = 3 * (np.arange(256) % 16 - 8)
        points = (origins[:, None] + corners).reshape(-1, 3)
        codes = np.arange(256)[:, None]
        weights = (1 + np.arange(8, dtype=np.float32) / 8)[None, :]
        samples = np.where(codes & (1 << np.arange(8)), -weights, weights).ravel()

        leaves, inverse = np.unique(points >> 3, axis=0, return_inverse=True)
        x, y, z = (points & 7).T
        addresses = inverse.reshape(-1) * 512 + x * 64 + y * 8 + z
        order = np.argsort(addresses)
        mask = np.zeros(len(leaves) * 512, dtype=bool)
        mask[addresses] = True
        p = wp.array(points, wp.vec3i, device=device)
        wp.synchronize_device(device)
        native = fvdb.Grid.from_ijk(wp.to_torch(p))
        raw = wp.to_torch(wp.array(samples, float, device=device))
        wp.synchronize_device(device)
        # Invert the permutation from input points to fVDB's native ordering.
        native_samples = raw[native.ijk_to_index(wp.to_torch(p)).argsort()]
        expected = native.marching_cubes(native_samples)
        for layout in ("tree", "hash"):
            with self.subTest(layout=layout):
                grid = sv.build_grid(wp.array(leaves, wp.vec3i, device=device), wp.array(mask, device=device), layout)
                actual = sv.marching_cubes(grid, wp.array(samples[order], float, device=device))
                check_mesh(actual, points[order], expected, native.ijk.cpu().numpy())

    @unittest.skipUnless(
        os.environ.get("SPVOL_STUDY_DATA") and importlib.util.find_spec("fvdb") and wp.is_cuda_available(),
        "requires the scan fixtures, fVDB and CUDA",
    )
    def test_scan_bands(self):
        fvdb = importlib.import_module("fvdb")
        root = Path(os.environ["SPVOL_STUDY_DATA"]) / "scans"
        sizes = map(int, os.environ.get("SPVOL_SCAN_RESOLUTIONS", "256").split(","))
        device = "cuda:0"
        for n in sizes:
            for model in ("armadillo", "buddha", "bunny", "dragon"):
                with np.load(root / f"{model}-{n}.npz") as archive:
                    leaves = archive["coords"]
                    samples = archive["values"].ravel()
                keep = np.abs(samples) <= 2
                addresses = np.flatnonzero(keep)
                offsets = np.stack(((addresses >> 6) & 7, (addresses >> 3) & 7, addresses & 7), axis=1)
                source = (leaves[addresses >> 9] * 8 + offsets).astype(np.int32)
                points = wp.array(source, wp.vec3i, device=device)
                values = wp.array(samples[keep], float, device=device)
                wp.synchronize_device(device)
                ijk = wp.to_torch(points)
                native = fvdb.Grid.from_ijk(ijk)
                permutation = native.ijk_to_index(ijk).argsort()
                expected = native.marching_cubes(wp.to_torch(values)[permutation])
                native_ijk = native.ijk.cpu().numpy()
                for layout in ("tree", "hash"):
                    with self.subTest(model=model, n=n, layout=layout):
                        grid = sv.build_grid(
                            wp.array(leaves, wp.vec3i, device=device), wp.array(keep, device=device), layout
                        )
                        actual = sv.marching_cubes(grid, values, snap_tolerance=1e-5)
                        # fVDB interpolates the world-space endpoints in float32. Allow
                        # two ulps at this scene's scale; edge keys and oriented faces are exact.
                        atol = 2 * np.spacing(np.float32(np.abs(source).max()))
                        check_mesh(actual, source, expected, native_ijk, atol=atol)
