# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


class TestRaySampling(unittest.TestCase):
    def test_cone_phase_across_gaps(self):
        sites = [(i, 0, 0) for i in (*range(3, 9), *range(15, 23))]
        # The second run aligns to the last full step in the first run. The
        # first full bin there retains that width before growth resumes.
        reference = [
            [3, 3.5],
            [3.5, 4.375],
            [4.375, 5.46875],
            [5.46875, 6.8359375],
            [6.8359375, 8.544921875],
            [8.544921875, 9],
            [15, 17.08984375],
            [17.08984375, 19.22607421875],
            [19.22607421875, 23],
        ]
        for device in wp.get_devices():
            origins = wp.array([[0, 0.5, 0.5], [0, 1.5, 0.5]], wp.vec3d, device=device)
            directions = wp.full(2, wp.vec3d(1, 0, 0), device=device)
            for layout in ("tree", "hash"):
                grid = sv.build_from_voxels(wp.array(sites, wp.vec3i, device=device), layout=layout)
                rows = sv.trace_rays(grid, origins, directions, (3, 0, 0), (23, 1, 1))
                offsets, bins = sv.uniform_ray_samples(rows, 0.5, cone_angle=0.25)
                np.testing.assert_array_equal(offsets.numpy(), [0, 9, 9])
                np.testing.assert_array_equal(bins.numpy(), reference)
                _, bins = sv.uniform_ray_samples(rows, 0.5, cone_angle=0.25, t_min=4.125, t_max=15.25)
                values = bins.numpy()
                self.assertEqual(values[0, 0], 4.125)
                self.assertEqual(values[0, 1], 4.125 * 1.25)
                np.testing.assert_array_equal(values[-1], [15, 15.25])
                self.assertEqual((values[:, 1] - values[:, 0]).sum(), 9 - 4.125 + 0.25)
                _, bins = sv.uniform_ray_samples(rows, 0.5, cone_angle=0.25, t_min=9, t_max=15)
                self.assertEqual(len(bins), 0)

    def test_cone_capacity_resolution_and_cap(self):
        def sample(rows, lo, hi, step, angle):
            rows.times = wp.array([[lo, hi]], wp.vec2d, device=rows.offsets.device)
            return sv.uniform_ray_samples(rows, step, t_min=lo, cone_angle=angle)[1].numpy()

        for device in wp.get_devices():
            rows = sv.RaySegments()
            rows.offsets = wp.array([0, 1, 1], wp.int64, device=device)
            rows.background_lengths = wp.zeros(2, float, device=device)

            # The cap applies even when the product of finite t and angle overflows.
            lo = 1e20
            hi = lo + 4e10
            values = sample(rows, lo, hi, 1, 1e300)
            self.assertEqual(values[0, 0], lo)
            self.assertEqual(values[-1, 1], hi)
            np.testing.assert_array_equal(values[1:, 0], values[:-1, 1])
            np.testing.assert_allclose(values[:3, 1] - values[:3, 0], 1e10, rtol=2e-6)
            for bounds in ((0, 1, 2.0**-40, 2.0**-42), (1e290, np.nextafter(1e290, np.inf), 1.0, 0.1)):
                with self.assertRaisesRegex(ValueError, "capacity|resolution"):
                    sample(rows, *bounds)
            for angle in (-0.1, np.nan, np.inf):
                with self.assertRaisesRegex(ValueError, "cone_angle"):
                    sample(rows, 0, 1, 1.0, angle)

    def test_partition_clipping_gaps_and_capacity(self):
        for device in wp.get_devices():
            grid = sv.build_from_voxels(wp.array([[0, 0, 0], [1, 0, 0], [3, 0, 0]], wp.vec3i, device=device))
            origins = wp.array([[-0.25, 0.5, 0.5], [-0.25, 2, 0.5]], wp.vec3d, device=device)
            directions = wp.array([[1, 0, 0], [2, 0, 0]], wp.vec3d, device=device)
            rows = sv.trace_rays(grid, origins, directions, (0, 0, 0), (4, 1, 1))
            offsets, bins = sv.uniform_ray_samples(rows, 0.75, t_min=0.5, t_max=4)
            np.testing.assert_array_equal(offsets.numpy(), [0, 5, 5])
            np.testing.assert_array_equal(
                bins.numpy(), [[0.5, 0.75], [0.75, 1.5], [1.5, 2.25], [3.25, 3.75], [3.75, 4]]
            )
            _, bins = sv.uniform_ray_samples(rows, 8)
            np.testing.assert_array_equal(bins.numpy(), [[0.25, 2.25], [3.25, 4.25]])
            offsets, bins = sv.uniform_ray_samples(rows, 0.75, t_min=2.25, t_max=3.25)
            np.testing.assert_array_equal(offsets.numpy(), [0, 0, 0])
            self.assertEqual(len(bins), 0)
            for step in (-1, 0, np.nan, np.inf, 2**-31, 2**-100):
                with self.assertRaises(ValueError):
                    sv.uniform_ray_samples(rows, step)

            # The last consecutive bin ending at 2**53 remains representable.
            far = wp.array([[-(2.0**53 - 4), 0.5, 0.5]], wp.vec3d, device=device)
            rows = sv.trace_rays(grid, far, directions[:1], (0, 0, 0), (4, 1, 1))
            _, bins = sv.uniform_ray_samples(rows, 1.0)
            start = 2**53 - 4
            np.testing.assert_array_equal(
                bins.numpy(), [[start, start + 1], [start + 1, start + 2], [start + 3, start + 4]]
            )

    def test_midpoint_selection_at_gaps_and_window_edges(self):
        # The incoming widths before a run matter for the cone case.
        cells = [[i, 0, 0] for i in (0, 1, 4, 6, 7)]
        first = [[0.25, 1], [1, 1.75], [1.75, 2.5], [4.75, 5.5]]
        second = [[0.625, 1.375], [1.375, 2.125], [4.375, 5.125]]
        for device in wp.get_devices():
            near = wp.array([0.25, -1, 0.625, -1, 0.25, -1], wp.float64, device=device)[::2]
            far = wp.array([7.125, 6.875, 0.8], wp.float64, device=device)
            o = wp.full(3, wp.vec3d(-0.5, 0.5, 0.5), device=device)
            d = wp.full(3, wp.vec3d(1, 0, 0), device=device)
            for layout in ("tree", "hash"):
                grid = sv.build_from_voxels(wp.array(cells, wp.vec3i, device=device), layout)
                path = sv.trace_rays(grid, o, d, (0, 0, 0), (8, 1, 1))
                for angle, last in ((0.0, 7.0), (0.125, 7.03125)):
                    offsets, bins = sv.uniform_ray_samples(
                        path, 0.75, t_min=near, t_max=far, cone_angle=angle, mode="midpoint"
                    )
                    # Last ray returns the entire first bin, straddling both matter and far.
                    np.testing.assert_array_equal(offsets.numpy(), [0, 5, 8, 9])
                    np.testing.assert_array_equal(bins.numpy(), [*first, [6.25, last], *second, [0.25, 1]])
                with self.assertRaisesRegex(ValueError, "mode"):
                    sv.uniform_ray_samples(path, 1.0, mode="invalid")

    def test_midpoint_ties_capacity_and_resolution(self):
        def sample(rows, lo, hi, step, near=0.0):
            rows.times = wp.array([[lo, hi]], wp.vec2d, device=rows.offsets.device)
            return sv.uniform_ray_samples(rows, step, t_min=near, mode="midpoint")[1].numpy()

        for device in wp.get_devices():
            rows = sv.RaySegments()
            rows.offsets = wp.array([0, 1], wp.int64, device=device)
            rows.background_lengths = wp.zeros(1, float, device=device)

            # At the first boundary tie fVDB rounds the run's start forward.
            np.testing.assert_array_equal(sample(rows, 0.5, 2.5, 1), [[1, 2]])
            np.testing.assert_array_equal(sample(rows, np.nextafter(0.5, 0), 2.5, 1), [[0, 1], [1, 2]])
            self.assertEqual(len(sample(rows, 0, 0.5, 1)), 0)
            for exponent in (-1074, -1022, -500, 0, 500, 1018):
                unit = 2.0**exponent
                starts = np.arange(8, 28, 4, dtype=float)
                expected = np.column_stack((starts, starts + 4)) * unit
                np.testing.assert_array_equal(sample(rows, 9 * unit, 30 * unit, 4 * unit), expected)
            max_time = float(np.finfo(np.float64).max)
            self.assertEqual(len(sample(rows, 1e308, 1.1e308, 1e308, 1e308)), 0)
            with self.assertRaisesRegex(ValueError, "resolution"):
                sample(rows, 1e308, max_time, 1e308, 1e308)
            with self.assertRaisesRegex(ValueError, "capacity"):
                sample(rows, 0, 1, 2.0**-40)
            lo = np.nextafter(2.0**54, np.inf)
            hi = np.nextafter(lo, np.inf)
            np.testing.assert_array_equal(sample(rows, lo, hi, hi - lo, lo), [[lo, hi]])
            with self.assertRaisesRegex(ValueError, "resolution"):
                sample(rows, lo, hi, 1, lo)

    def test_varying_depth_windows_and_strides(self):
        near = np.array([0.125, 2.25, 0, 1.4, 6.3], dtype="d")
        far = np.array([7, 3.8, 5.3, np.inf, 10], dtype="d")
        for device in wp.get_devices():
            grid = sv.build_from_voxels(wp.array([[i, 0, 0] for i in (0, 1, 3, 4, 7)], wp.vec3i, device=device))
            origins = wp.array([[-0.25, 0.5, 0.5]] * 4 + [[0, 2, 0]], wp.vec3d, device=device)
            directions = wp.full(len(near), wp.vec3d(1, 0, 0), device=device)
            rows = sv.trace_rays(grid, origins, directions, (0, 0, 0), (8, 1, 1))
            reversed_near = wp.array(near[::-1].copy(), wp.float64, device=device)
            near_array = wp.array(
                ptr=reversed_near.ptr + 8 * (len(near) - 1),
                shape=(len(near),),
                strides=(-8,),
                dtype=wp.float64,
                device=device,
            )
            far_array = wp.array(np.repeat(far, 2), wp.float64, device=device)[::2]
            # Higher-precision host numbers must describe a nonempty binary64 window.
            if np.finfo(np.longdouble).eps < np.finfo(float).eps:
                above_one = np.nextafter(np.longdouble(1), np.longdouble(2))
                with self.assertRaisesRegex(ValueError, "t_min"):
                    sv.uniform_ray_samples(rows, 1.0, t_min=1.0, t_max=above_one)
            for angle in (0.0, 0.125):
                for lo, hi in ((near_array, far_array), (0.0, far_array), (near_array, np.inf)):
                    offsets, bins = sv.uniform_ray_samples(rows, 0.375, t_min=lo, t_max=hi, cone_angle=angle)
                    offsets, bins = offsets.numpy(), bins.numpy()
                    for i in range(len(near)):
                        sub = sv.trace_rays(grid, origins[i : i + 1], directions[i : i + 1], (0, 0, 0), (8, 1, 1))
                        _, expected = sv.uniform_ray_samples(
                            sub,
                            0.375,
                            cone_angle=angle,
                            t_min=near[i] if isinstance(lo, wp.array) else lo,
                            t_max=far[i] if isinstance(hi, wp.array) else hi,
                        )
                        np.testing.assert_array_equal(bins[offsets[i] : offsets[i + 1]], expected.numpy())
            # Even a ray that misses the grid must have a valid window.
            for invalid in (-1, np.nan, np.inf, 12):
                bad = near.copy()
                bad[-1] = invalid
                with self.assertRaisesRegex(ValueError, "t_min"):
                    sv.uniform_ray_samples(rows, 1.0, t_min=wp.array(bad, wp.float64, device=device), t_max=far_array)
            for bad in (near_array[:1], wp.zeros(len(near), wp.float32, device=device)):
                with self.assertRaisesRegex(ValueError, "one float64"):
                    sv.uniform_ray_samples(rows, 1.0, t_min=bad)
