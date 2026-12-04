# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


class TestDualContour(unittest.TestCase):
    def test_plane_with_aliased_rows(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=str(device), layout=layout):
                    grid = sv.build_box((-3, -3, -3), (3, 3, 3), layout=layout, device=device)
                    p = sv.active_voxels(grid).numpy()
                    ids = np.zeros((len(p), 2), dtype=np.int32)
                    ids[:, 1] = p[:, 0] < 0
                    view = sv.index_map(grid, 0, wp.array(ids, device=device)[:, 1])
                    for scale in (1.0e-32, 1.0, 1.0e32):
                        features = wp.array([0.75 * scale, -0.25 * scale], float, device=device, requires_grad=True)
                        with wp.Tape() as tape:
                            v, f, normals = sv.dual_contour(view, features)
                        pts, faces = v.numpy(), f.numpy()
                        self.assertEqual((len(v), len(f)), (36, 50))
                        np.testing.assert_allclose(pts[:, 0], -0.75, atol=2e-7)
                        np.testing.assert_array_equal(normals.numpy(), np.tile([1, 0, 0], (len(v), 1)))
                        a, b, c = pts[faces].transpose(1, 0, 2)
                        self.assertTrue(np.all(np.cross(b - a, c - a)[:, 0] > 0))
                        # Both feature rows contribute to every crossing. Scale the
                        # cotangent to keep the feature derivative well conditioned.
                        seed = np.zeros_like(pts)
                        seed[:, 0] = scale / len(v)
                        tape.backward(grads={v: wp.array(seed, wp.vec3, device=device)})
                        np.testing.assert_allclose(features.grad.numpy(), [-0.25, -0.75], atol=3e-6)

    def test_sharp_closed_box(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_box((-5, -5, -5), (5, 5, 5), layout=layout, device=device)
                p = sv.active_voxels(grid).numpy()
                distance = np.max(np.abs(p), axis=1) - 2.7
                v, f, n = sv.dual_contour(grid, wp.array(distance, float, device=device))
                pts, faces = v.numpy(), f.numpy()
                edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
                distinct, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
                np.testing.assert_array_equal(count, 2)
                self.assertEqual(len(v) - len(distinct) + len(f), 2)
                a, b, c = pts[faces].transpose(1, 0, 2)
                self.assertGreater(np.sum(a * np.cross(b, c)) / 6, 0.0)
                np.testing.assert_allclose(np.linalg.norm(n.numpy(), axis=1), 1.0, atol=1e-6)
                # In the positive corner cell, all three tangent planes meet.
                # Their crossing centroid is (2+0.7/3,)*3.
                corner = pts[np.all(pts > 2, axis=1)]
                self.assertEqual(len(corner), 1)
                self.assertLess(np.linalg.norm(corner[0] - 2.7), np.sqrt(3) * (0.7 - 0.7 / 3))

    def test_missing_samples_and_nonfinite_values(self):
        points = np.indices((2, 5, 5)).reshape(3, -1).T - (1, 2, 2)
        points = points[np.any(points != (0, 0, 0), axis=1)]
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_from_voxels(wp.array(points, wp.vec3i, device=device), layout)
                p = sv.active_voxels(grid).numpy()
                v, f, _ = sv.dual_contour(grid, wp.array(p[:, 0] + 0.5, float, device=device))
                self.assertEqual(len(v), 0)
                self.assertEqual(len(f), 0)  # every interior edge fan touches a missing cell
                for missing in (np.nan, np.inf):
                    data = p[:, 0].astype(np.float32)
                    data[-1] = missing
                    with self.assertRaisesRegex(ValueError, "finite"):
                        sv.dual_contour(grid, wp.array(data, device=device))
                # Opposite signed-lattice limit planes never complete a cube.
                edge = points.copy()
                edge[:, 0] = np.where(points[:, 0] < 0, -(2**31), 2**31 - 1)
                grid = sv.build_from_voxels(wp.array(edge, wp.vec3i, device=device), layout)
                s = sv.active_voxels(grid).numpy()[:, 0]
                self.assertEqual(len(sv.dual_contour(grid, wp.array(s, float, device=device))[0]), 0)

    def test_drop_isolated_cell_next_to_a_meshed_patch(self):
        p = np.indices((2, 4, 4)).reshape(3, -1).T
        island = np.indices((2, 2, 2)).reshape(3, -1).T + np.array([0, 8, 0])
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_from_voxels(wp.array(np.vstack((p, island)), wp.vec3i, device=device), layout)
                x = sv.active_voxels(grid).numpy()[:, 0]
                v, f, _ = sv.dual_contour(grid, wp.array(x - 0.375, float, device=device))
                self.assertEqual((len(v), len(f)), (9, 8))
                np.testing.assert_array_equal(np.unique(f.numpy()), np.arange(9))
                self.assertLess(v.numpy()[:, 1].max(), 4)

    def test_qef_and_normal_directional_derivatives(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_box((-4, -4, -4), (4, 4, 4), layout=layout, device=device)
                x, y, z = sv.active_voxels(grid).numpy().astype(np.float64).T
                data = (x + 0.13 * y - 0.08 * z + 0.06 * y * z + 0.024 * x * x - 0.394).astype(np.float32)
                direction = np.sin(0.17 * x - 0.73 * y + 0.29 * z).astype(np.float32)
                values = wp.array(data, device=device, requires_grad=True)
                with wp.Tape() as tape:
                    v, f, n = sv.dual_contour(grid, values)
                rng = np.random.default_rng(50835)
                # Use unclipped interior vertices with stable, fully supported gradients.
                p = v.numpy()
                keep = (np.abs(p).max(1) < 2.1) & (np.abs(p - np.rint(p)).min(1) > 0.025)
                self.assertGreater(keep.sum(), 5)
                dv, dn = ((rng.uniform(-1, 1, p.shape) * keep[:, None]).astype(np.float32) for _ in range(2))
                tape.backward(grads={v: wp.array(dv, wp.vec3, device=device), n: wp.array(dn, wp.vec3, device=device)})
                self.assertTrue(np.any(values.grad.numpy()))
                measured = np.dot(values.grad.numpy().astype(np.float64), direction)
                step = 0.001
                energies = []
                for delta in (-step, step):
                    trial = wp.array(data + delta * direction, device=device)
                    a, faces, normals = sv.dual_contour(grid, trial)
                    np.testing.assert_array_equal(faces.numpy(), f.numpy())
                    energies.append(
                        np.sum(a.numpy() * dv, dtype=np.float64) + np.sum(normals.numpy() * dn, dtype=np.float64)
                    )
                self.assertAlmostEqual(measured, (energies[1] - energies[0]) / (2 * step), delta=4e-4)
