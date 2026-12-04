# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _probe(field: sv.ValueField, points: wp.array[wp.vec3i], out: wp.array[float]):
    i = wp.tid()
    out[i] = sv.read_value(field, points[i])


def _values(field, points):
    device = field.values.device
    query = wp.array(points, wp.vec3i, device=device)
    result = wp.empty(len(query), float, device=device)
    wp.launch(_probe, len(query), [field, query], [result], device=device)
    return result.numpy()


class TestPrimitives(unittest.TestCase):
    def test_distances_and_band(self):
        # NanoVDB v14.0.0 createLevelSetSphere<double>/createLevelSetTorus<double>.
        # Direct native counts at width 3 and 0.375 are given below.
        center = (-3.125, 1.0, -2.0)
        points = np.indices((57, 57, 57), dtype=np.int32).reshape(3, -1).T - 28
        dx, dy, dz = (points - center).T
        cases = (
            (sv.level_set_sphere, (14.25,), np.sqrt(dx * dx + dy * dy + dz * dz) - 14.25, (15588, 1949)),
            (sv.level_set_torus, (15.125, 5.0), np.hypot(np.hypot(dx, dz) - 15.125, dy) - 5.0, (17756, 2318)),
        )
        for device in wp.get_devices():
            for build, radii, exact, counts in cases:
                for width, count in zip((3.0, 0.375), counts, strict=True):
                    for layout in ("tree", "hash"):
                        with self.subTest(device=str(device), builder=build.__name__, width=width, layout=layout):
                            field = build(*radii, center=center, half_width=width, layout=layout, device=device)
                            result = _values(field, points)
                            np.testing.assert_allclose(result, np.clip(exact, -width, width), rtol=0, atol=2e-7)
                            np.testing.assert_array_equal(np.abs(result) < width, np.abs(exact) < width)
                            self.assertEqual(np.count_nonzero(np.abs(result) < width), count)
                            self.assertEqual(field.grid.active_count, len(field.grid.leaf_coords) * 512)

    def test_signed_tiles_and_cut(self):
        # The centers of these aligned tiles lie deep inside a sphere or its cutter.
        queries = np.array([[3, 3, 3], [28, 4, 3], [62, 4, 3], [188, 0, 0], [-8, 3, 4]])
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                sphere = sv.level_set_sphere(43.0, center=(3.5, 3.5, 3.5), device=device, layout=layout)
                torus = sv.level_set_torus(24.0, 8.0, center=(3.5, 3.5, 3.5), device=device, layout=layout)
                self.assertFalse(np.any(np.all(sphere.grid.leaf_coords.numpy() == (0, 0, 0), axis=1)))
                a = _values(sphere, queries)
                b = _values(torus, queries)
                np.testing.assert_array_equal(a, [-3, -3, 3, 3, -3])
                np.testing.assert_array_equal(b, [3, -3, 3, 3, 3])
                np.testing.assert_array_equal(
                    _values(sv.csg_field(sphere, torus, "difference"), queries), np.maximum(a, -b)
                )
                flowed = sv.mean_curvature_flow(sphere, 0.05, half_width=3.0)
                self.assertTrue(np.isfinite(flowed.values.numpy()).all())
                self.assertEqual(_values(flowed, queries[:1])[0], -3.0)

    def test_meshing_closed_surfaces(self):
        center = (0.15, -0.3, 0.4)
        for device in wp.get_devices():
            for build, args, euler in ((sv.level_set_sphere, (7.65,), 2), (sv.level_set_torus, (12.2, 4.4), 0)):
                for width in (3, 0.125):
                    with self.subTest(device=str(device), builder=build.__name__, half_width=width):
                        field = build(*args, center=center, half_width=width, layout="hash", device=device)
                        verts, tris, _ = sv.marching_cubes(field.grid, field.values)
                        indices = tris.numpy()
                        edges = np.sort(indices[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
                        edges, counts = np.unique(edges, axis=0, return_counts=True)
                        self.assertGreater(len(indices), 0)
                        np.testing.assert_array_equal(counts, 2)
                        self.assertEqual(len(verts) - len(edges) + len(indices), euler)

    def test_subvoxel_cutoff_and_bounds(self):
        for device in wp.get_devices():
            for build, args in ((sv.level_set_sphere, ()), (sv.level_set_torus, (5.0,))):
                empty = build(*args, np.nextafter(1.5, 0), center=(-4.2, 3.1, 0), device=device)
                self.assertEqual(empty.grid.active_count, 0)
                np.testing.assert_array_equal(_values(empty, [[-4, 3, 0], [0, 0, 0]]), [3, 3])
                self.assertGreater(build(*args, 1.5, device=device).grid.active_count, 0)
            # An unsaturated analytic distance can round to the float32 boundary.
            field = sv.level_set_sphere(2.00000001, half_width=3, device=device)
            self.assertLess(5 - 2.00000001, 3)
            self.assertEqual(_values(field, [[5, 0, 0]])[0], field.background)
            for offset in (-(2**31) + 32, 2**31 - 33):
                center = (offset + 0.25, -2, 3)
                field = sv.level_set_sphere(4.5, center=center, device=device)
                points = [[offset + 4, -2, 3], [offset + 5, -2, 3], [offset - 5, -2, 3]]
                np.testing.assert_array_equal(_values(field, points), [-0.75, 0.25, 0.75])

    def test_bad_parameters(self):
        for radius in (0, -2, np.inf, np.nan):
            with self.assertRaises(ValueError):
                sv.level_set_sphere(radius, device="cpu")
        for major, minor in ((np.inf, 1.5), (2, 2), (-1, 4), (3, 0)):
            with self.assertRaises(ValueError):
                sv.level_set_torus(major, minor, device="cpu")
        for kwargs in (
            {"half_width": 0},
            {"half_width": 1e-80},
            {"half_width": np.inf},
            {"center": (np.nan, 0, 0)},
            {"center": (1,)},
            {"center": (2**31 - 3, 0, 0)},
            {"layout": "other"},
        ):
            with self.assertRaises(ValueError):
                sv.level_set_sphere(8.0, device="cpu", **kwargs)
        # Spatial extent fits int32 but the sign box cannot be scanned in int32.
        with self.assertRaisesRegex(ValueError, "tile scan"):
            sv.level_set_sphere(10000.0, device="cpu")
