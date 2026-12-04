# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

import warp_spvol as sv


def _grid(coords, layout, device):
    return sv.build_from_voxels(wp.array(np.asarray(coords, np.int32).reshape(-1, 3), wp.vec3i, device=device), layout)


def _canonical(coords):
    return coords[np.lexsort(coords.T[::-1])]


class TestResampling(unittest.TestCase):
    def test_full_blocks_without_voxel_expansion(self):
        octants = np.indices((2, 2, 2), dtype=np.int32).reshape(3, -1).T
        leaves = np.vstack((octants - np.array([8, 0, 4]), octants + np.array([20, -8, 12])))
        slots = np.indices((8, 8, 8), dtype=np.int32).reshape(3, -1).T
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                for source in (leaves, leaves[:-1]):
                    storage = wp.array(np.repeat(source, 2, axis=0), wp.vec3i, device=device)
                    grid = sv.build_blocks(storage[::2], layout)
                    points = (source[:, None] * 8 + slots).reshape(-1, 3)
                    with patch("warp_spvol._src.resampling.active_voxels", side_effect=AssertionError):
                        for factor in (2, 4, 8, 16):
                            coarse = sv.coarsen_grid(grid, factor)
                            np.testing.assert_array_equal(
                                _canonical(sv.active_voxels(coarse).numpy()), np.unique(points // factor, axis=0)
                            )
                        for factor in ((2, 2, 2), (3, 1, 2)):
                            fine = sv.refine_grid(grid, factor)
                            offsets = np.indices(factor, dtype=np.int32).reshape(3, -1).T
                            expected = (source[:, None] * factor + offsets).reshape(-1, 3)
                            np.testing.assert_array_equal(_canonical(fine.leaf_coords.numpy()), _canonical(expected))
                            self.assertEqual(len(fine.masks), 0)
                            self.assertEqual(fine.active_count, 512 * len(expected))

    def test_full_block_refinement_limits(self):
        def blocks(x, device):
            return sv.build_blocks(wp.array([[a, 0, 0] for a in x], wp.vec3i, device=device), "hash")

        for device in wp.get_devices():
            grid = blocks([-(2**27), 2**27 - 1], device)
            leaves = sv.refine_grid(grid).leaf_coords.numpy()
            self.assertEqual(leaves[:, 0].min(), -(2**28))
            self.assertEqual(leaves[:, 0].max(), 2**28 - 1)
            for x in ([-(2**27) - 1], [2**27]):
                with self.assertRaisesRegex(ValueError, "coordinates"):
                    sv.refine_grid(blocks(x, device))
            with self.assertRaisesRegex(ValueError, "addressing"):
                sv.refine_grid(grid, 128)

    def test_signed_coarsening_and_refinement(self):
        points = np.array([[-9, -4, -1], [-8, -3, 0], [0, 0, 0], [2, 4, 6], [16, -19, 2]], np.int32)
        for device in wp.get_devices():
            for layout in ("hash", "tree"):
                g = _grid(points, layout, device)
                for factor in (1, 2, 4, 8, 16):
                    with self.subTest(device=str(device), layout=layout, factor=factor):
                        parents = sv.coarsen_grid(g, factor)
                        np.testing.assert_array_equal(
                            _canonical(sv.active_voxels(parents).numpy()), np.unique(points // factor, axis=0)
                        )
                        children = sv.refine_grid(g, factor)
                        self.assertEqual(children.directory.tree, g.directory.tree)
                        offsets = np.indices((factor,) * 3, dtype=np.int32).reshape(3, -1).T
                        expected = (points[:, None] * factor + offsets).reshape(-1, 3)
                        np.testing.assert_array_equal(
                            _canonical(sv.active_voxels(children).numpy()), _canonical(expected)
                        )
                        np.testing.assert_array_equal(
                            _canonical(sv.active_voxels(sv.coarsen_grid(children, factor)).numpy()), _canonical(points)
                        )

    def test_empty_and_int32_limits(self):
        for device in wp.get_devices():
            grid = _grid([[-(2**31), -1, 2**31 - 1]], "hash", device)
            parent = sv.coarsen_grid(grid, np.int32(2))
            np.testing.assert_array_equal(sv.active_voxels(parent).numpy(), [[-(2**30), -1, 2**30 - 1]])
            children = sv.active_voxels(sv.refine_grid(parent)).numpy()
            self.assertIn((-(2**31), -1, 2**31 - 1), map(tuple, children))
            with self.assertRaisesRegex(ValueError, "coordinates"):
                sv.refine_grid(grid, 2)
            with self.assertRaisesRegex(ValueError, "addressing"):
                sv.refine_grid(parent, np.int64(2**20))
            for factor in (0, -1, (3, 0, 1), (2, 2), 2**31):
                with self.assertRaisesRegex(ValueError, "factor"):
                    sv.coarsen_grid(parent, factor)
            coords = wp.array([[0, 0, 0], [2**28 - 1, 0, 0]], wp.vec3i, device=device)
            flags = np.zeros(1024, dtype=bool)
            flags[5] = True
            with_empty_leaf = sv.build_grid(coords, wp.array(flags, device=device), "hash")
            self.assertEqual(sv.refine_grid(with_empty_leaf).active_count, 8)
            empty = _grid([], "tree", device)
            self.assertEqual(sv.refine_grid(empty, 2**30).active_count, 0)
            self.assertEqual(sv.coarsen_grid(empty, 2**30).active_count, 0)

    def test_axis_factors_and_external_feature_rows(self):
        pts = np.array([[-4097, -130, -8], [-7, -5, -1], [0, 0, 0], [2, 3, 5], [127, 15, 9]], np.int32)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = _grid(pts, layout, device)
                for factor in (3, (1, 3, 7), (2, 1, 4), (3, 2, 1)):
                    extent = np.broadcast_to(factor, (3,))
                    coarse = sv.coarsen_grid(grid, factor)
                    np.testing.assert_array_equal(
                        _canonical(sv.active_voxels(coarse).numpy()), np.unique(pts // extent, axis=0)
                    )
                    children = sv.refine_grid(grid, factor)
                    d = np.indices(tuple(extent), dtype=np.int64).reshape(3, -1).T
                    expected = (pts[:, None] * extent + d).reshape(-1, 3)
                    np.testing.assert_array_equal(_canonical(sv.active_voxels(children).numpy()), _canonical(expected))
                    # Exercise both row aliases and the background at one absent parent.
                    parent_coords = sv.active_voxels(grid).numpy()
                    rows = np.arange(len(parent_coords), dtype=np.int32) % 3
                    lookup = dict(zip(map(tuple, parent_coords), rows, strict=True))
                    view = sv.index_map(grid, 0, wp.array(rows, device=device))
                    subset = _grid(np.vstack([expected[::3], [324, 765, -3]]), layout, device)
                    expected_rows = np.array(
                        [lookup.get(tuple(p // extent), 0) for p in sv.active_voxels(subset).numpy()]
                    )
                    features = wp.array([[1, 2], [-2, 3], [4, -6]], float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        out = sv.inject_features(view, features, subset, factor)
                    np.testing.assert_array_equal(out.numpy(), features.numpy()[expected_rows])
                    tape.backward(grads={out: wp.ones_like(out)})
                    np.testing.assert_array_equal(
                        features.grad.numpy(), np.broadcast_to(np.bincount(expected_rows, minlength=3)[:, None], (3, 2))
                    )

    def test_axis_refinement_at_lattice_limits(self):
        for device in wp.get_devices():
            limit = 2**31 // 3
            points = [[-(2**31), -limit, 0], [2**31 - 1, limit - 1, 0]]
            grid = _grid(points, "hash", device)
            fine = sv.refine_grid(grid, (1, 3, 2))
            np.testing.assert_array_equal(
                _canonical(sv.active_voxels(sv.coarsen_grid(fine, (1, 3, 2))).numpy()), points
            )
            for bad in (-limit - 1, limit):
                with self.assertRaisesRegex(ValueError, "coordinates"):
                    sv.refine_grid(_grid([[0, bad, 0]], "hash", device), (1, 3, 2))
            with self.assertRaisesRegex(ValueError, "addressing"):
                sv.refine_grid(grid, (1, 65536, 65536))
            empty = _grid([], "tree", device)
            self.assertEqual(sv.refine_grid(empty, (2**31 - 1,) * 3).active_count, 0)

    def test_pool_and_inject_gradients(self):
        pts = np.array([[-3, -1, 1], [-2, -1, 0], [-1, -1, 1], [2, 3, 4], [1, 2, 3], [5, 0, 2]], np.int32)
        # The output domain omits an occupied parent and adds an unoccupied one.
        coarse_pts = np.concatenate((np.unique(pts[:-1] // 2, axis=0), [[42, 0, 0]]))
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                g = _grid(pts, layout, device)
                coarse = _grid(coarse_pts, "hash" if layout == "tree" else "tree", device)
                fine_pos = sv.active_voxels(g).numpy()
                coarse_pos = sv.active_voxels(coarse).numpy()
                ranks = {tuple(p): i for i, p in enumerate(coarse_pos)}
                # Two active ranks can refer to the same external row. The background can alias one too.
                rows = np.arange(len(pts), dtype=np.int32) % 3 + 1
                source = sv.index_map(g, 2, wp.array(rows, device=device))
                for dtype, width in ((wp.float32, 1), (wp.vec3, 3), (wp.float32, 32)):
                    with self.subTest(device=str(device), layout=layout, width=width):
                        data = np.arange(4 * width, dtype=np.float32).reshape(4, width) - 5.25
                        values = wp.array(
                            data.reshape(-1) if width == 1 else data, dtype, device=device, requires_grad=True
                        )
                        with wp.Tape() as tape:
                            pooled = sv.pool_features(source, values, coarse)
                        weights = np.arange(len(ranks) * width, dtype=np.float32).reshape(-1, width) - 3.5
                        seed = wp.array(weights.reshape(-1) if width == 1 else weights, dtype, device=device)
                        tape.backward(grads={pooled: seed})
                        expected = np.zeros_like(weights)
                        expected_grad = np.zeros_like(data)
                        for p, r in zip(fine_pos, rows, strict=True):
                            j = ranks.get(tuple(p // 2))
                            if j is not None:
                                expected[j] += data[r] / 8
                                expected_grad[r] += weights[j] / 8
                        np.testing.assert_array_equal(pooled.numpy().reshape(-1, width), expected)
                        np.testing.assert_array_equal(values.grad.numpy().reshape(-1, width), expected_grad)

                        for factor in (1, 2, 4):
                            dst = np.array([[799, 0, 0], [-1, -1, 2], [1, 2, 3], [-2, -1, 0], [4, 7, 8]], np.int32)
                            target = _grid(dst, layout, device)
                            p = sv.active_voxels(target).numpy()
                            by_position = dict(zip(map(tuple, fine_pos), rows, strict=True))
                            ix = np.array([by_position.get(tuple(v // factor), 2) for v in p])
                            values.grad.zero_()
                            with wp.Tape() as tape:
                                injected = sv.inject_features(source, values, target, factor)
                            tape.backward(grads={injected: wp.ones_like(injected)})
                            np.testing.assert_array_equal(injected.numpy().reshape(-1, width), data[ix])
                            grad = np.zeros_like(data)
                            np.add.at(grad, ix, 1)
                            np.testing.assert_array_equal(values.grad.numpy().reshape(-1, width), grad)

    def test_validation(self):
        grid = _grid([[0, 0, 0]], "hash", "cpu")
        view = sv.index_map(grid, 2)
        for values in (
            wp.zeros(2, device="cpu"),
            wp.zeros(3, dtype=int, device="cpu"),
            wp.zeros((3, 1, 1), device="cpu"),
        ):
            with self.assertRaisesRegex(ValueError, "feature row"):
                sv.pool_features(view, values, grid)
        if wp.is_cuda_available():
            with self.assertRaisesRegex(ValueError, "same device"):
                sv.inject_features(view, wp.ones(3, device="cpu"), _grid([], "hash", "cuda:0"))
