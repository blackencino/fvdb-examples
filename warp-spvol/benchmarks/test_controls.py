# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import unittest

import numpy as np
import warp as wp

from . import benchmark_fvdb, benchmark_resampling, benchmark_sampling


class TestBenchmarkControls(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires native fVDB resampling")
    def test_anisotropic_grids(self):
        def sorted_coords(case, grid):
            pts = case._coords(grid)
            return pts[np.lexsort(pts.T[::-1])]

        native = benchmark_resampling.GridResampling()
        native.setup("fvdb")
        factors = ((3, 2, 1), (1, 3, 4))
        for layout in ("tree", "hash"):
            case = benchmark_resampling.GridResampling()
            case.setup(layout)
            for f in factors:
                for op in ("_coarsen", "_refine"):
                    with self.subTest(factor=f, layout=layout, operation=op):
                        np.testing.assert_array_equal(
                            sorted_coords(case, getattr(case, op)(f)), sorted_coords(native, getattr(native, op)(f))
                        )

    def test_index_grid_oracle_includes_the_background_row(self):
        points = np.array([[0, 0, 0]], np.int32)
        values = np.array([2, -1.25])
        q = np.array([[0.5, 0.25, 0], [8, 2, 1]], np.float32)
        sample, dv, dq = benchmark_sampling._oracle(points, values, q)
        np.testing.assert_allclose(sample, [-1.25 + 0.375 * 3.25, -1.25])
        np.testing.assert_allclose(dv, [0.375, 1.625])
        np.testing.assert_allclose(dq, [[-0.75 * 3.25, -0.5 * 3.25, -0.375 * 3.25], [0, 0, 0]])

    def test_native_geometry_control_detects_wrong_connectivity(self):
        p = np.eye(3, dtype=np.float32) * 20.4 + np.array([0.27, -0.18, 0.16])
        v = wp.array(p, wp.vec3, device="cpu")
        f = wp.array([[0, 1, 2]], wp.vec3i, device="cpu")
        endpoints = wp.array([[0, 1], [2, 3], [4, 5]], wp.vec2i, device="cpu")
        source = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [5, 0, 0]], np.int32)
        reference = (v, f, endpoints)
        for face in ([[0, 0, 0]], [[0, 2, 1]]):
            with self.subTest(face=face), self.assertRaises(AssertionError):
                benchmark_fvdb.SurfaceExtraction._check_shape(
                    (v, wp.array(face, wp.vec3i, device="cpu"), endpoints), source, reference, source
                )
        rotated = wp.array([[1, 2, 0]], wp.vec3i, device="cpu")
        benchmark_fvdb.SurfaceExtraction._check_shape((v, rotated, endpoints), source, reference, source)
