# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import itertools
import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np
import warp as wp

import warp_spvol as sv


def _oracle(points, interior):
    counts = Counter()
    for xyz in points:
        for step in itertools.product((0, 1), repeat=3):
            corner = tuple(int(p) + s for p, s in zip(xyz, step, strict=True))
            if max(corner) < 2**31:
                counts[corner] += 1
    return {p for p, n in counts.items() if n == 8 or not interior}


@wp.kernel
def _ranks(grid: sv.Grid, points: wp.array[wp.vec3i], out: wp.array[int]):
    i = wp.tid()
    out[i] = sv.voxel_index(grid, points[i])


class TestDual(unittest.TestCase):
    def _check_dual(self, grid, interior):
        expected = _oracle(sv.active_voxels(grid).numpy(), interior)
        result = sv.dual_grid(grid, exclude_border=interior)
        corners = sv.active_voxels(result)
        self.assertEqual(result.directory.tree, grid.directory.tree)
        self.assertEqual(result.active_count, len(expected))
        self.assertEqual(set(map(tuple, corners.numpy())), expected)
        if len(corners):
            ranks = wp.empty(len(corners), int, device=corners.device)
            wp.launch(_ranks, len(corners), [result, corners], [ranks], device=corners.device)
            np.testing.assert_array_equal(ranks.numpy(), np.arange(len(expected)))
        return result

    def _check_edges(self, grid):
        xyz = sv.active_voxels(grid).numpy()
        vertices, edges = sv.edge_network(grid)
        self.assertEqual(len(vertices), 8 * len(xyz))
        self.assertEqual(len(edges), 12 * len(xyz))
        self.assertEqual(vertices.dtype, wp.vec3d)
        self.assertEqual(edges.dtype, wp.vec2i)
        if len(xyz):
            corners = np.array(list(itertools.product([-0.5, 0.5], repeat=3)))
            np.testing.assert_array_equal(vertices.numpy().reshape(-1, 8, 3), xyz[:, None, :] + corners)
            pairs = edges.numpy().reshape(-1, 12, 2) - 8 * np.arange(len(xyz))[:, None, None]
            expected = {(a, b) for a in range(8) for b in range(a + 1, 8) if (a ^ b) in (1, 2, 4)}
            self.assertEqual(set(map(tuple, np.sort(pairs[0], axis=1))), expected)
            np.testing.assert_array_equal(pairs, np.broadcast_to(pairs[0], pairs.shape))

    def test_masked_support_and_interior(self):
        rng = np.random.default_rng(273)
        points = rng.integers(-10, 11, (437, 3), dtype=np.int32)
        cube = np.indices((4, 4, 4)).reshape(3, -1).T + np.array([4095, -9, 7])
        points = np.vstack((points, cube, cube)).astype(np.int32)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    grid = sv.build_from_voxels(wp.array(points, wp.vec3i, device=device), layout)
                    self._check_dual(grid, False)
                    self._check_dual(grid, True)
                    self._check_edges(grid)

    def test_dense_cube_and_second_dual(self):
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.array([[-1, 0, 1]], wp.vec3i, device=device))
            outer = self._check_dual(grid, False)
            self.assertEqual(outer.active_count, 9**3)
            self.assertEqual(self._check_dual(grid, True).active_count, 7**3)
            second = self._check_dual(outer, True)
            # Each dual subtracted 0.5 from the origin, so subtract one from the labels.
            self.assertEqual(
                set(map(tuple, sv.active_voxels(second).numpy() - 1)), set(map(tuple, sv.active_voxels(grid).numpy()))
            )
            self._check_edges(grid)

    def test_empty_and_lattice_extremes(self):
        low, high = -(2**31), 2**31 - 1
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                for pts in ([], [[low, low, low], [high, high, high], [high, low, 0]]):
                    grid = sv.build_from_voxels(wp.array(pts, wp.vec3i, device=device), layout)
                    self._check_dual(grid, False)
                    self._check_dual(grid, True)
                    self._check_edges(grid)
            leaves = wp.array([[0, 0, 0]], wp.vec3i, device=device)
            inactive = sv.build_grid(leaves, wp.zeros(512, dtype=bool, device=device))
            self.assertEqual(len(self._check_dual(inactive, False).leaf_coords), 0)

    def test_wireframe_address_limit(self):
        # Exercise the count before allocating any output payload.
        grid = sv.Grid()
        grid.active_count = (2**31 - 1) // 12 + 1
        with self.assertRaisesRegex(ValueError, "wireframe output"):
            sv.edge_network(grid)

    def test_full_leaf_dual_address_limit(self):
        grid = sv.build_blocks(wp.array([[0, 0, 0]], wp.vec3i, device="cpu"), "hash")
        with patch("warp_spvol._src.dual._dilated_leaves", return_value=range(2**22)):
            with self.assertRaisesRegex(ValueError, "dense leaf addresses"):
                sv.dual_grid(grid)
