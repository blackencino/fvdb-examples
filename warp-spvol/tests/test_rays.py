# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest
from fractions import Fraction

import numpy as np
import warp as wp

from warp_spvol._src.field import index_map
from warp_spvol._src.grid import build_from_voxels
from warp_spvol._src.rays import occupied_intervals, trace_rays, transmission


class TestRays(unittest.TestCase):
    def test_oblique_near_corner_has_one_representable_segment(self):
        # Each (plane - origin) / direction evaluates to 1.125 in ordinary binary64.
        # Exact input arithmetic rounds the second boundary one ULP later.
        origin = (-7.125, 0.25315163498479903, 0.25)
        direction = (1.0, 0.6638652133468452, 0.0)
        entry = float((Fraction(-6) - Fraction(origin[0])) / Fraction(direction[0]))
        leave = float((Fraction(1) - Fraction(origin[1])) / Fraction(direction[1]))
        self.assertEqual(leave, np.nextafter(entry, np.inf))
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    g = build_from_voxels(wp.array([[-6, 0, 0]], wp.vec3i, device=device), layout)
                    rows = trace_rays(
                        g,
                        wp.array([origin], wp.vec3d, device=device),
                        wp.array([direction], wp.vec3d, device=device),
                        (-8, 0, 0),
                        (-3, 3, 1),
                    )
                    np.testing.assert_array_equal(rows.times.numpy(), [[entry, leave]])

                    # At a clipped entry even the correctly rounded y position is 2;
                    # the ray still belongs to voxel y=1 for one time ULP.
                    g = build_from_voxels(wp.array([[-6, 1, 0]], wp.vec3i, device=device), layout)
                    dy = 0.22222222222222218
                    self.assertEqual(float(Fraction(1.75) + Fraction(entry) * Fraction(dy)), 2.0)
                    self.assertEqual(float(Fraction(0.25) / Fraction(dy)), leave)
                    rows = trace_rays(
                        g,
                        wp.array([(-7.125, 1.75, 0.25)], wp.vec3d, device=device),
                        wp.array([(1.0, dy, 0.0)], wp.vec3d, device=device),
                        (-6, 0, 0),
                        (0, 4, 1),
                    )
                    np.testing.assert_array_equal(rows.times.numpy(), [[entry, leave]])

                    # A genuine oblique tie exits (1,0) directly into (0,1).
                    # Splitting it would manufacture a segment of the off-diagonal (0,0).
                    g = build_from_voxels(wp.array([[0, 0, 0]], wp.vec3i, device=device), layout)
                    o2 = (1.562500000000001, 0.015624999999998057, -0.625)
                    d2 = (-0.5, 0.875, 1.0)
                    self.assertEqual((1 - Fraction(o2[0])) / Fraction(d2[0]), (1 - Fraction(o2[1])) / Fraction(d2[1]))
                    rows = trace_rays(
                        g,
                        wp.array([o2], wp.vec3d, device=device),
                        wp.array([d2], wp.vec3d, device=device),
                        (-1, -1, -1),
                        (3, 3, 2),
                    )
                    self.assertEqual(len(rows.ranks), 0)

                    # These are different real crossings with an identical rounded timestamp.
                    g = build_from_voxels(wp.array([[1, 0, 0]], wp.vec3i, device=device), layout)
                    o3, d3 = (-(2**42), -(2**42) + 2**-10, 0.5), (1.0, 1.0 - 2**-52, 0.0)
                    ta, tb = (1 - Fraction(o3[0])) / Fraction(d3[0]), (1 - Fraction(o3[1])) / Fraction(d3[1])
                    self.assertLess(ta, tb)
                    self.assertEqual(float(ta), float(tb))
                    rows = trace_rays(
                        g,
                        wp.array([o3], wp.vec3d, device=device),
                        wp.array([d3], wp.vec3d, device=device),
                        (0, 0, 0),
                        (3, 3, 1),
                    )
                    self.assertEqual(len(rows.ranks), 0)

    def test_precision_limit_reached_after_entry(self):
        limit = 2**53
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                for sign in (1, -1):
                    with self.subTest(device=device, layout=layout, sign=sign):
                        start = -sign * (limit - 4)
                        o = wp.array([[start, 0.5, 0.5]], wp.vec3d, device=device)
                        d = wp.array([[sign, 0, 0]], wp.vec3d, device=device)
                        coords = [(x if sign > 0 else -1 - x, 0, 0) for x in range(12)]
                        grid = build_from_voxels(wp.array(coords, wp.vec3i, device=device), layout)
                        low, high = ((0, 0, 0), (4, 1, 1)) if sign > 0 else ((-4, 0, 0), (0, 1, 1))
                        rows = trace_rays(grid, o, d, low, high)
                        endpoints = np.arange(limit - 4, limit + 1, dtype=np.int64)
                        np.testing.assert_array_equal(
                            rows.times.numpy(), np.column_stack((endpoints[:-1], endpoints[1:]))
                        )
                        np.testing.assert_array_equal(rows.lengths.numpy(), np.ones(4))
                        # The five-cell exit rounds *down* to the preceding face. The
                        # twelve-cell exit is strictly beyond the representable prefix.
                        for n in (5, 12):
                            low, high = ((0, 0, 0), (n, 1, 1)) if sign > 0 else ((-n, 0, 0), (0, 1, 1))
                            with self.assertRaisesRegex(ValueError, "ray times"):
                                trace_rays(grid, o, d, low, high)

    def test_intervals_and_shared_background_adjoint(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    points = wp.array([(0, 0, 0), (1, 0, 0), (8, 0, 0)], wp.vec3i, device=device)
                    grid = build_from_voxels(points, layout)
                    origins = wp.array([(-4, 0.5, 0.5), (10, 0.5, 0.5), (0, 1, 0), (0, 0, 0)], wp.vec3, device=device)
                    directions = wp.array([(2, 0, 0), (-1, 0, 0), (1, 0, 0), (0, 0, 0)], wp.vec3, device=device)
                    rows = trace_rays(grid, origins, directions, (-2, 0, 0), (10, 1, 1))
                    np.testing.assert_array_equal(rows.offsets.numpy(), [0, 3, 6, 6, 6])
                    np.testing.assert_allclose(rows.background_lengths.numpy(), [9, 9, 0, 0])
                    offsets, intervals = occupied_intervals(rows)
                    np.testing.assert_array_equal(offsets.numpy(), [0, 2, 4, 4, 4])
                    np.testing.assert_allclose(intervals.numpy(), [[2, 3], [6, 6.5], [1, 2], [8, 10]])
                    mapping = index_map(grid, 0, wp.array([0, 1, 1], int, device=device))
                    density = wp.array([0.1, 0.2], float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        signal = transmission(rows, mapping, density)
                    tape.backward(grads={signal: wp.ones_like(signal)})
                    expected = np.exp(-1.4)
                    np.testing.assert_allclose(signal.numpy(), [expected, expected, 1, 1], rtol=2e-6)
                    np.testing.assert_allclose(density.grad.numpy(), -2 * expected * np.array([10, 2]), rtol=2e-6)
                    fd = []
                    for axis in range(2):
                        delta = np.eye(2, dtype=np.float32)[axis] * 0.001
                        base = density.numpy()
                        results = [
                            transmission(rows, mapping, wp.array(base + sign * delta, device=device)).numpy().sum()
                            for sign in (1, -1)
                        ]
                        fd.append((results[0] - results[1]) / 0.002)
                    np.testing.assert_allclose(density.grad.numpy(), fd, rtol=2e-4, atol=2e-4)

    def test_corner_tie_and_empty_batch(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    voxels = wp.array([[-1, -1, -1], [0, 0, 0], [1, 0, 0]], wp.vec3i, device=device)
                    grid = build_from_voxels(voxels, layout)
                    origin = wp.array([[1, 1, 1]], wp.vec3, device=device)
                    direction = wp.array([[-1, -1, -1]], wp.vec3, device=device)
                    rows = trace_rays(grid, origin, direction, (-3, -3, -3), (2, 2, 2))
                    np.testing.assert_array_equal(rows.offsets.numpy(), [0, 2])
                    np.testing.assert_allclose(rows.lengths.numpy(), [3**0.5, 3**0.5])
                    np.testing.assert_allclose(rows.background_lengths.numpy(), [2 * 3**0.5])
                    empty = wp.empty(0, wp.vec3, device=device)
                    offsets, spans = occupied_intervals(trace_rays(grid, empty, empty, (0, 0, 0), (1, 1, 1)))
                    np.testing.assert_array_equal(offsets.numpy(), [0])
                    self.assertEqual(len(spans), 0)

    def test_unbounded_upper_face_and_oblique_large_coordinates(self):
        # The rightmost legal voxel needs 2**31 as the box's exclusive upper face.
        maximum = 2**31 - 1
        points = np.array([(maximum - i, y, z) for i in (0, 1, 3, 5) for y, z in ((2, 2), (1, 1), (0, 0))], np.int32)
        origins = np.array(
            [
                (maximum + 1.0, 2.5, 2.5),
                (maximum - 6.75, -0.25, -0.25),
                (maximum + 0.875, 1.375, 1.375),
                (maximum - 5.75, -1.0, 0.25),
            ]
        )
        directions = np.array([(-2, 0, 0), (1.0, 0.375, 0.375), (-0.75, -0.125, -0.125), (1, 0.5, 0.25)])
        # Intersect individual unit boxes in float64, independent of the traversal.
        reference = []
        for o, d in zip(origins, directions, strict=True):
            intervals = []
            for p in points.astype(np.float64):
                parallel = d == 0
                if (parallel & ((o < p) | (o >= p + 1))).any():
                    continue
                moving = ~parallel
                t0 = (p[moving] - o[moving]) / d[moving]
                t1 = (p[moving] + 1 - o[moving]) / d[moving]
                start, end = max(0, np.minimum(t0, t1).max()), np.maximum(t0, t1).min()
                if end > start:
                    intervals.append((start, end))
            reference.append(sorted(intervals))
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=str(device), layout=layout):
                    grid = build_from_voxels(wp.array(points, dtype=wp.vec3i, device=device), layout)
                    rows = trace_rays(
                        grid,
                        wp.array(origins, dtype=wp.vec3d, device=device),
                        wp.array(directions, dtype=wp.vec3d, device=device),
                        (maximum - 7, -2, -2),
                        (maximum + 1, 6, 6),
                    )
                    offsets, times = rows.offsets.numpy(), rows.times.numpy()
                    for i, intervals in enumerate(reference):
                        actual = times[offsets[i] : offsets[i + 1]]
                        np.testing.assert_allclose(actual, np.array(intervals).reshape(-1, 2), rtol=0, atol=2e-14)
                        np.testing.assert_allclose(
                            rows.lengths.numpy()[offsets[i] : offsets[i + 1]],
                            np.diff(actual).ravel() * np.linalg.norm(directions[i]),
                            rtol=2e-6,
                        )

    def test_direction_scale_and_empty_domain(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=str(device), layout=layout):
                    grid = build_from_voxels(wp.array([[0, 0, 0], [2, 0, 0]], wp.vec3i, device=device), layout)
                    origin = wp.array([[-1, 0.5, 0.5]] * 3, wp.vec3d, device=device)
                    scale = np.array([1e200, 1e-200, 1e-301])
                    direction = wp.array(np.column_stack([scale, np.zeros((3, 2))]), wp.vec3d, device=device)
                    rows = trace_rays(grid, origin, direction, (0, 0, 0), (3, 1, 1))
                    np.testing.assert_array_equal(rows.offsets.numpy(), [0, 2, 4, 6])
                    np.testing.assert_array_equal(rows.lengths.numpy(), np.ones(6))
                    np.testing.assert_array_equal(rows.background_lengths.numpy(), np.ones(3))
                    times = rows.times.numpy().reshape(3, 2, 2) * scale[:, None, None]
                    np.testing.assert_allclose(times, np.tile([[1, 2], [3, 4]], (3, 1, 1)), rtol=1e-14)
                    density = wp.array([0.1, 0.1, 0.2], float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        y = transmission(rows, index_map(grid, 2), density)
                    tape.backward(grads={y: wp.ones_like(y)})
                    np.testing.assert_allclose(y.numpy(), np.exp(-0.4), rtol=2e-7)
                    np.testing.assert_allclose(density.grad.numpy(), -3 * np.exp(-0.4), rtol=2e-7)
                    empty = build_from_voxels(wp.empty(0, wp.vec3i, device=device), layout)
                    # Full int32 span: constant-time even with the flat leaf directory.
                    rays = wp.array([[-(2.0**31), 0.5, 0.5]], wp.vec3d, device=device)
                    d = wp.array([[1, 0, 0]], wp.vec3d, device=device)
                    rows = trace_rays(empty, rays, d, (-(2**31), 0, 0), (2**31, 1, 1))
                    self.assertEqual(float(rows.background_lengths.numpy()[0]), 2**32)
                    for o, velocity in ((-1e20, 1.0), (-1.0, 1e-310)):
                        with self.assertRaisesRegex(ValueError, "ray times"):
                            trace_rays(
                                grid,
                                wp.array([[o, 0.5, 0.5]], wp.vec3d, device=device),
                                wp.array([[velocity, 0, 0]], wp.vec3d, device=device),
                                (0, 0, 0),
                                (3, 1, 1),
                            )

    def test_sparse_wide_box_keeps_background(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    grid = build_from_voxels(wp.array([[0, 2, 0], [1, 2, 0]], wp.vec3i, device=device), layout)
                    origins = wp.array([[-(2**27), 2.5, 0.5], [-(2**27), 9.5, 0.5]], wp.vec3d, device=device)
                    directions = wp.array([[2, 0, 0], [2, 0, 0]], wp.vec3d, device=device)
                    rows = trace_rays(grid, origins, directions, (-(2**27), 0, 0), (2**27, 16, 1))
                    np.testing.assert_array_equal(rows.offsets.numpy(), [0, 2, 2])
                    np.testing.assert_array_equal(rows.times.numpy(), [[2**26, 2**26 + 0.5], [2**26 + 0.5, 2**26 + 1]])
                    np.testing.assert_array_equal(rows.lengths.numpy(), [1.0, 1.0])
                    np.testing.assert_array_equal(
                        rows.background_lengths.numpy(), np.array([2**28 - 2, 2**28], np.float32)
                    )
                    # Select the background-only ray, completely disjoint from the allocated leaf.
                    mapping = index_map(grid, 2)
                    density = wp.array([0.1, 0.2, 1 / 2**28], float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        signal = transmission(rows, mapping, density)
                    tape.backward(grads={signal: wp.array([0.0, 1.0], float, device=device)})
                    np.testing.assert_allclose(signal.numpy(), np.exp([-1.3, -1.0]), rtol=2e-6)
                    np.testing.assert_allclose(density.grad.numpy(), [0, 0, -np.exp(-1) * 2**28], rtol=2e-6)
                    # Caller and storage boxes never meet along x, even though their yz slabs overlap.
                    disjoint = trace_rays(grid, origins, directions, (-100, 0, 0), (-36, 16, 1))
                    np.testing.assert_array_equal(disjoint.offsets.numpy(), [0, 0, 0])
                    np.testing.assert_array_equal(disjoint.background_lengths.numpy(), [64.0, 64.0])

    def test_scaled_oblique_rays_against_unit_boxes(self):
        rng = np.random.default_rng(403)
        points = np.unique(rng.integers(-8, 9, (1100, 3)), axis=0).astype(np.int32)
        origins = rng.uniform(-13, 13, (384, 3))
        directions = rng.uniform(-5, 5, origins.shape)
        scales = np.exp2(rng.uniform(-750, 750, len(origins)))

        def slab(o, d, low, high):
            a, b = (low - o) / d, (high - o) / d
            return np.maximum(np.minimum(a, b).max(axis=-1), 0), np.maximum(a, b).min(axis=-1)

        bounds = ((-27, -24, -36), (34, 26, 22))
        expected = []
        for o, d in zip(origins, directions, strict=True):
            t0, t1 = slab(o, d, points, points + 1)
            present = t1 > t0
            intervals = np.stack([t0[present], t1[present]], axis=1)
            intervals = intervals[np.argsort(intervals[:, 0])]
            lengths = np.diff(intervals, axis=1).ravel() * np.linalg.norm(d)
            start, stop = slab(o, d, *bounds)
            expected.append((intervals, lengths, max(0, stop - start) * np.linalg.norm(d) - lengths.sum()))
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    grid = build_from_voxels(wp.array(points, wp.vec3i, device=device), layout)
                    rows = trace_rays(
                        grid,
                        wp.array(origins, wp.vec3d, device=device),
                        wp.array(directions * scales[:, None], wp.vec3d, device=device),
                        *bounds,
                    )
                    offsets, times, lengths = rows.offsets.numpy(), rows.times.numpy(), rows.lengths.numpy()
                    bg = rows.background_lengths.numpy()
                    for i, (interval, physical, outside) in enumerate(expected):
                        a, b = offsets[i : i + 2]
                        np.testing.assert_allclose(times[a:b] * scales[i], interval, rtol=3e-11, atol=1e-14)
                        np.testing.assert_allclose(lengths[a:b], physical, rtol=1e-6, atol=1e-9)
                        np.testing.assert_allclose(bg[i], outside, rtol=1e-6, atol=2e-6)
