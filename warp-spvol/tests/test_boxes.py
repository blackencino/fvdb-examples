# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import math
import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


def _oracle(sites, centers, lower, upper, mode):
    result = []
    for center in centers:
        a, b = center + lower, center + upper
        af, bf = np.floor(a), np.floor(b)
        lo, hi = af + (a - af >= 0.5), bf + (b - bf >= 0.5)
        hits = np.count_nonzero(((sites >= lo) & (sites <= hi)).all(axis=1))
        size = math.prod(int(y) - int(x) + 1 for x, y in zip(lo, hi, strict=True))
        result.append(hits == size if mode == "all" else hits > 0)
    return result


class TestBoxQueries(unittest.TestCase):
    def test_dense_and_masked_boxes(self):
        leaf = np.indices((8, 8, 8), dtype=np.int32).reshape(3, -1).T
        sites = np.concatenate([leaf - [8, 0, 0], leaf, leaf + 8])
        masked = sites[(sites[:, 0] + 3 * sites[:, 1] + 7 * sites[:, 2]) % 5 != 1]
        rng = np.random.default_rng(412)
        centers = np.concatenate(
            [
                rng.integers((-10, -4, -4), (18, 18, 18), size=(200, 3)) / 2,
                [[-0.5, 1.5, 2.5], [7.5, 7.5, 7.5], [15.5, 15.5, 15.5]],
            ]
        )
        for device in wp.get_devices():
            array = wp.array(np.repeat(centers, 2, axis=0), wp.vec3d, device=device)[::2]
            for layout in ("tree", "hash"):
                full_grid = sv.build_blocks(
                    wp.array([[-1, 0, 0], [0, 0, 0], [1, 1, 1]], wp.vec3i, device=device), layout
                )
                mask_grid = sv.build_from_voxels(wp.array(masked, wp.vec3i, device=device), layout)
                for grid, source in ((full_grid, sites), (mask_grid, masked)):
                    for lo, hi in (
                        ((0, 0, 0), (0, 0, 0)),
                        ((-1.5, -1, -0.5), (2, 0, 3.5)),
                        ((-3, -7, -1), (3, 1, 1)),
                        ((-0.25, -0.5, -0.5), (0.25, 0.5, 0.5)),
                        ((-24, 0, 0), (24, 0, 0)),
                    ):
                        for mode in ("all", "any"):
                            with self.subTest(device=str(device), layout=layout, lower=lo, upper=hi, mode=mode):
                                result = sv.query_boxes(grid, array, lo, hi, mode=mode)
                                np.testing.assert_array_equal(result.numpy(), _oracle(source, centers, lo, hi, mode))

    def test_huge_and_external_boxes(self):
        lo, hi = -(2**31), 2**31 - 1
        sites = [[lo, lo, lo], [lo, 0, 4], [0, 0, 0], [hi, hi, hi]]
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_from_voxels(wp.array(sites, wp.vec3i, device=device), layout)
                centers = wp.array([[0, 0, 0], [0, 0, 4], [0, 0, 5], [0, hi, hi]], wp.vec3d, device=device)
                # Strips which cross 2**32 potential voxel centers and skip empty roots.
                np.testing.assert_array_equal(
                    sv.query_boxes(grid, centers, (-1e308, 0, 0), (1e308, 0, 0)).numpy(), [True, True, False, True]
                )
                np.testing.assert_array_equal(sv.query_boxes(grid, centers, -1e308, 1e308, mode="all").numpy(), False)
                np.testing.assert_array_equal(sv.query_boxes(grid, centers, -1e308, 1e308).numpy(), True)
                q = wp.array(
                    [[lo - 1, lo, lo], [hi + 1, hi, hi], [np.nan, 0, 0], [np.inf, 0, 0]], wp.vec3d, device=device
                )
                np.testing.assert_array_equal(sv.query_boxes(grid, q).numpy(), False)
                np.testing.assert_array_equal(
                    sv.query_boxes(grid, q, (-1, 0, 0), (1, 0, 0)).numpy(), [True, True, False, False]
                )
                np.testing.assert_array_equal(sv.query_boxes(grid, q, (-1, 0, 0), (1, 0, 0), mode="all").numpy(), False)

    def test_half_open_cells_and_closed_boxes(self):
        for device in wp.get_devices():
            grid = sv.build_from_voxels(wp.array([[0, 0, 0]], wp.vec3i, device=device))
            x = np.array(
                [
                    np.nextafter(-0.5, -np.inf),
                    -0.5,
                    np.nextafter(-0.5, np.inf),
                    np.nextafter(0.5, -np.inf),
                    0.5,
                    np.nextafter(0.5, np.inf),
                ]
            )
            c = wp.array(np.column_stack([x, np.zeros_like(x), np.zeros_like(x)]), wp.vec3d, device=device)
            for mode in ("all", "any"):
                np.testing.assert_array_equal(
                    sv.query_boxes(grid, c, mode=mode).numpy(), [False, True, True, True, False, False]
                )
            origin = wp.array([[0, 0, 0]], wp.vec3i, device=device)
            # The upper end at +0.5 samples the higher cell as well.
            self.assertFalse(sv.query_boxes(grid, origin, (-0.5, 0, 0), (0.5, 0, 0), mode="all").numpy()[0])
            self.assertTrue(sv.query_boxes(grid, origin, (-0.5, 0, 0), (0.5, 0, 0), mode="any").numpy()[0])
            grid = sv.build_from_voxels(wp.array([[0, 0, 0], [8388609, 0, 0]], wp.vec3i, device=device))
            near_face = np.nextafter(np.float32(0.5), np.float32(0))
            c = wp.array([[near_face, 0, 0], [0.5, 0, 0], [8388609, 0, 0]], wp.vec3f, device=device)
            np.testing.assert_array_equal(sv.query_boxes(grid, c).numpy(), [True, False, True])

    def test_empty_and_invalid(self):
        for device in wp.get_devices():
            grid = sv.build_grid(wp.zeros(1, wp.vec3i, device=device), wp.zeros(512, bool, device=device))
            c = wp.zeros(1, wp.vec3f, device=device)
            for mode in ("all", "any"):
                self.assertFalse(sv.query_boxes(grid, c, mode=mode).numpy()[0])
                self.assertEqual(len(sv.query_boxes(grid, wp.empty(0, wp.vec3f, device=device), mode=mode)), 0)
            for kwargs in (
                {"upper": (0, -1, 0)},
                {"lower": (np.nan, 0, 0)},
                {"upper": (np.inf, 0, 0)},
                {"lower": (0, 0)},
                {"mode": "fraction"},
            ):
                with self.assertRaises(ValueError):
                    sv.query_boxes(grid, c, **kwargs)
            with self.assertRaises(ValueError):
                sv.query_boxes(grid, wp.zeros(2, float, device=device))
