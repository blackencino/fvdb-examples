# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


def _intersect(o, d, cells):
    hits = []
    for rank, p in enumerate(cells):
        enter, exit_ = 0.0, np.inf
        for a in range(3):
            if d[a] == 0:
                if not p[a] <= o[a] < p[a] + 1:
                    exit_ = -1.0
                    break
            else:
                t0, t1 = (p[a] - o[a]) / d[a], (p[a] + 1 - o[a]) / d[a]
                enter, exit_ = max(enter, min(t0, t1)), min(exit_, max(t0, t1))
        if exit_ > enter and np.any(d):
            hits.append((enter, exit_, rank))
    return min(hits, default=(-1.0, -1.0, -1))


class TestFirstActive(unittest.TestCase):
    def test_first_intervals_and_misses(self):
        rng = np.random.default_rng(338)
        cells = np.argwhere(rng.random((12, 7, 8)) < 0.2) - [6, 3, 4]
        origin = rng.integers(-30, 31, (96, 3)) / 4
        direction = rng.integers(-4, 5, (96, 3)) / 2
        bounds = ((-5, -1, -3), (5, 3, 4))
        for device in wp.get_devices():
            o = wp.array(origin, wp.vec3d, device=device)
            d = wp.array(direction, wp.vec3d, device=device)
            for layout in ("tree", "hash"):
                grid = sv.build_from_voxels(wp.array(cells, wp.vec3i, device=device), layout)
                xyz = sv.active_voxels(grid).numpy().astype(np.int64)
                inside = np.all((xyz >= bounds[0]) & (xyz < bounds[1]), axis=1)
                selected = np.flatnonzero(inside)
                ranks, times = sv.first_active(grid, o, d, *bounds)
                ref = [_intersect(p, v, xyz[inside]) for p, v in zip(origin, direction, strict=True)]
                np.testing.assert_allclose(times.numpy(), [row[:2] for row in ref], atol=1e-15)
                np.testing.assert_equal(ranks.numpy(), [selected[r] if r >= 0 else -1 for _, _, r in ref])
                rows = sv.trace_rays(grid, o, d, *bounds)
                offsets = rows.offsets.numpy()
                hit = np.diff(offsets) > 0
                first = offsets[:-1][hit]
                np.testing.assert_array_equal(ranks.numpy()[hit], rows.ranks.numpy()[first])
                np.testing.assert_array_equal(times.numpy()[hit], rows.times.numpy()[first])

    def test_ties_scale_extremes_and_early_exit(self):
        for device in wp.get_devices():
            cells = wp.array([[0, 0, 0], [2, 0, 0]], wp.vec3i, device=device)
            for layout in ("tree", "hash"):
                grid = sv.build_from_voxels(cells, layout)
                o = wp.array([[1 - 2.0**-44, 0.5, 0.5]], wp.vec3d, device=device)
                d = wp.array([[1e-309, 0, 0]], wp.vec3d, device=device)
                rank, interval = sv.first_active(grid, o, d, (0, 0, 0), (3, 1, 1))
                self.assertEqual(rank.numpy()[0], 0)
                np.testing.assert_allclose(interval.numpy(), [[0, 2.0**-44 / 1e-309]], rtol=1e-15)
                with self.assertRaisesRegex(ValueError, "rescale"):
                    sv.trace_rays(grid, o, d, (0, 0, 0), (3, 1, 1))
                with self.assertRaisesRegex(ValueError, "rescale"):
                    sv.first_active(grid, o, d, (2, 0, 0), (3, 1, 1))
                for edge, sign in ((-(2**31), -1), (2**31 - 1, 1)):
                    lone = sv.build_from_voxels(wp.array([[edge, 0, 0]], wp.vec3i, device=device), layout)
                    o = wp.array([[edge + 0.5, 0.5, 0.5], [edge, 1, 0], [np.nan, 0, 0]], wp.vec3d, device=device)
                    d = wp.array([[sign, sign, 0], [0, 0, 1], [1, 0, 0]], wp.vec3d, device=device)
                    rank, interval = sv.first_active(lone, o, d, (edge, 0, 0), (edge + 1, 1, 1))
                    np.testing.assert_array_equal(rank.numpy(), [0, -1, -1])
                    np.testing.assert_array_equal(interval.numpy(), [[0, 0.5], [-1, -1], [-1, -1]])
                empty = wp.empty(0, wp.vec3, device=device)
                rank, interval = sv.first_active(grid, empty, empty, (0, 0, 0), (3, 1, 1))
                self.assertEqual((len(rank), len(interval)), (0, 0))
