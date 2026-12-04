# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


class TestNeighborhood(unittest.TestCase):
    def test_off_grid_centers_row_order_and_lattice_limits(self):
        rng = np.random.default_rng(371)
        xyz = rng.integers(-7, 9, size=(390, 3), dtype=np.int32)
        xyz = np.vstack([xyz, [[-(2**31), 0, 0], [2**31 - 1, 0, 0]]]).astype(np.int32)
        queries = np.vstack((xyz[::5], xyz[-2:], [[2**30, 0, 0], [-(2**30), 0, 0], [0, 1, 0], [0, 1, 0]])).astype(
            np.int32
        )
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_from_voxels(wp.array(xyz, wp.vec3i, device=device), layout)
                coords = sv.active_voxels(grid).numpy()
                rank = {tuple(p): i for i, p in enumerate(coords)}
                q = wp.array(np.repeat(queries, 2, axis=0), wp.vec3i, device=device)[::2]
                for size, stride in (((3, 3, 3), 1), ((2, 1, 4), 2), ((1, 1, 1), 2**31 - 1)):
                    offset = np.indices(size).reshape(3, -1).T - (np.asarray(size) - 1) // 2
                    for source, centers in ((coords, None), (queries, q)):
                        expected = [
                            [rank.get(tuple(p), -1) for p in c.astype(np.int64) * stride + offset] for c in source
                        ]
                        actual = sv.neighbor_ranks(grid, centers, size, stride=stride).numpy()
                        np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(sv.convolution_stencil(grid).numpy(), sv.neighbor_ranks(grid).numpy())
                self.assertEqual(sv.neighbor_ranks(grid, q[:0]).shape, (0, 27))
                with self.assertRaisesRegex(ValueError, "stride"):
                    sv.neighbor_ranks(grid, stride=0)
                with self.assertRaisesRegex(ValueError, "centers"):
                    sv.neighbor_ranks(grid, wp.zeros(1, wp.vec3, device=device))
