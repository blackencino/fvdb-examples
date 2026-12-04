# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from warp_spvol import (
    active_voxels,
    build_from_voxels,
    index_map,
    inject_from_dense,
    inject_from_voxels,
    inject_to_dense,
    voxel_source_indices,
)


class TestDenseTransfer(unittest.TestCase):
    def test_clipped_round_trip_and_adjoints(self):
        origin = (-3, 4, 7)
        points = [(-4, 4, 7), (-3, 4, 7), (-1, 5, 7), (0, 5, 9), (1, 5, 7), (0, 6, 7)]
        shape = (4, 2, 3)
        data = np.arange(np.prod(shape) * 3, dtype=np.float64).reshape(*shape, 3) / 8
        seed = data + 0.25
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    grid = build_from_voxels(wp.array(points, wp.vec3i, device=device), layout)
                    xyz = active_voxels(grid).numpy() - origin
                    valid = ((xyz >= 0) & (xyz < shape)).all(axis=1)
                    indices = tuple(xyz[valid].T)
                    expected = np.zeros_like(data)
                    expected[indices] = data[indices]
                    expected_grad = np.zeros_like(data)
                    expected_grad[indices] = seed[indices]
                    expected_rows = np.zeros((len(points), 3))
                    expected_rows[valid] = data[indices]
                    # A strided image must work without an implicit flatten.
                    base = wp.array(np.repeat(data, 2, axis=1), wp.float64, device=device, requires_grad=True)
                    dense = base[:, ::2, :, :]
                    with wp.Tape() as tape:
                        rows = inject_from_dense(grid, dense, origin=origin)
                        result = inject_to_dense(grid, rows, shape, origin=origin)
                    tape.backward(grads={result: wp.array(seed, wp.float64, device=device)})
                    np.testing.assert_array_equal(rows.numpy(), expected_rows)
                    np.testing.assert_array_equal(result.numpy(), expected)
                    np.testing.assert_array_equal(dense.grad.numpy(), expected_grad)

    def test_indexed_background_alias_and_gradient(self):
        origin = (-2, 0, 0)
        points = [(-2, 0, 0), (0, 0, 0), (1, 0, 0), (8, 0, 0)]
        shape = (7, 1, 1)
        data = np.array([[0.25, -1], [777, 111], [-0.75, 0.25], [999, 888]], dtype=np.float32)
        seed = np.arange(1, 15, dtype=np.float32).reshape(*shape, 2)
        ids = np.array([0, 2, 0, 2, 2, 2, 2])
        expected_grad = np.zeros_like(data)
        np.add.at(expected_grad, ids, seed.reshape(-1, 2))
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    grid = build_from_voxels(wp.array(points, wp.vec3i, device=device), layout)
                    xyz = active_voxels(grid).numpy()
                    # The active voxel at x=1 aliases every missing voxel. The two active
                    # voxels at x=-2 and x=0 share another row. Unused table rows are valid.
                    rows = wp.array(np.where(xyz[:, 0] <= 0, 0, 2), wp.int32, device=device)
                    view = index_map(grid, 2, rows)
                    features = wp.array(data, float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        dense = inject_to_dense(view, features, shape, origin=origin)
                    tape.backward(grads={dense: wp.array(seed, float, device=device)})
                    np.testing.assert_array_equal(dense.numpy().reshape(-1, 2), data[ids])
                    np.testing.assert_array_equal(features.grad.numpy(), expected_grad)

    def test_int32_extremes_and_integer_features(self):
        low, high = -(2**31), 2**31 - 1
        for device in wp.get_devices():
            grid = build_from_voxels(wp.array([(low, 0, 0), (high - 1, 0, 0), (high, 0, 0)], wp.vec3i, device=device))
            dense = wp.array(np.array([17, 29], dtype=np.int64).reshape(2, 1, 1, 1), device=device)
            rows = inject_from_dense(grid, dense, origin=(high - 1, 0, 0))
            xyz = active_voxels(grid).numpy()
            np.testing.assert_array_equal(
                rows.numpy().ravel(), np.where(xyz[:, 0] == low, 0, np.where(xyz[:, 0] == high, 29, 17))
            )
            result = inject_to_dense(grid, rows, (2, 1, 1), origin=(high - 1, 0, 0))
            np.testing.assert_array_equal(result.numpy(), dense.numpy())
            with self.assertRaisesRegex(ValueError, "int32"):
                inject_to_dense(grid, rows, (2, 1, 1), origin=(high, 0, 0))

    def test_empty_boxes_and_invalid_inputs(self):
        for device in wp.get_devices():
            grid = build_from_voxels(wp.empty(0, wp.vec3i, device=device))
            a = wp.ones((1, 1), float, device=device)
            empty_features = wp.empty((0, 1), float, device=device)
            view = index_map(grid, 0)
            np.testing.assert_array_equal(inject_to_dense(grid, empty_features, (2, 3, 4)).numpy(), 0)
            np.testing.assert_array_equal(inject_to_dense(view, a, (2, 3, 4)).numpy(), 1)
            self.assertEqual(inject_to_dense(view, a, (0, 3, 4)).shape, (0, 3, 4, 1))
            self.assertEqual(inject_from_dense(grid, wp.empty((2, 0, 1, 3), float, device=device)).shape, (0, 3))
            with self.assertRaisesRegex(ValueError, "active voxel"):
                inject_to_dense(grid, a, (2, 3, 4))
            with self.assertRaisesRegex(ValueError, "rows"):
                inject_to_dense(view, empty_features, (2, 3, 4))
            with self.assertRaisesRegex(ValueError, "shape"):
                inject_to_dense(view, a, (1, -1, 2))
            with self.assertRaisesRegex(ValueError, "4D"):
                inject_from_dense(grid, a)
            with self.assertRaisesRegex(ValueError, "byte stride"):
                inject_to_dense(view, wp.ones((1, 64), float, device=device), (2, 4096, 4096))


class TestVoxelAssignment(unittest.TestCase):
    def test_duplicate_priority_strides_and_adjoints(self):
        coords = [(-8, 0, 1), (2147483647, 2, 3), (-2147483648, 2, 3), (1, 2, 3), (22, 11, 1)]
        input_coords = [coords[1], coords[0], (7, 7, 7), coords[0], coords[2], coords[0]]
        data = np.arange(24, dtype=np.float64).reshape(6, 4)
        starts = np.arange(20, dtype=np.float64).reshape(5, 4) + 110
        seeds = np.arange(10, dtype=np.float64).reshape(5, 2) + 1
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    grid = build_from_voxels(wp.array(coords, wp.vec3i, device=device), layout)
                    ranks = {tuple(p): i for i, p in enumerate(active_voxels(grid).numpy())}
                    voxels = wp.array(np.repeat(input_coords, 2, axis=0), wp.vec3i, device=device)[::2]
                    values = wp.array(data, wp.float64, device=device, requires_grad=True)[:, ::2]
                    initial = wp.array(starts, wp.float64, device=device, requires_grad=True)[:, 1::2]
                    winners = {ranks[p]: i for i, p in enumerate(input_coords) if p in ranks}
                    np.testing.assert_array_equal(
                        voxel_source_indices(grid, voxels).numpy(), [winners.get(i, -1) for i in range(len(ranks))]
                    )
                    expected = starts[:, 1::2].copy()
                    dvalues = np.zeros_like(data[:, ::2])
                    dinit = seeds.copy()
                    for rank, row in winners.items():
                        expected[rank] = data[row, ::2]
                        dvalues[row] = seeds[rank]
                        dinit[rank] = 0
                    with wp.Tape() as tape:
                        out = inject_from_voxels(grid, voxels, values, initial=initial)
                    tape.backward(grads={out: wp.array(seeds, wp.float64, device=device)})
                    np.testing.assert_array_equal(out.numpy(), expected)
                    np.testing.assert_array_equal(values.grad.numpy(), dvalues)
                    np.testing.assert_array_equal(initial.grad.numpy(), dinit)
                    np.testing.assert_array_equal(initial.numpy(), starts[:, 1::2])

    def test_vectors_integer_defaults_and_empty_inputs(self):
        for device in wp.get_devices():
            points = wp.array([(0, 0, 0), (8, 0, 0)], wp.vec3i, device=device)
            grid = build_from_voxels(points)
            sites = active_voxels(grid).numpy()[:, 0]
            values = wp.array([(1.0, 2.0, 3.0)], wp.vec3, device=device)
            out = inject_from_voxels(grid, points[:1], values, default_value=wp.vec3(4, 5, 6))
            np.testing.assert_array_equal(out.numpy(), np.where(sites[:, None] == 0, [[1, 2, 3]], [[4, 5, 6]]))
            empty = wp.empty(0, wp.vec3i, device=device)
            ints = wp.empty(0, wp.int64, device=device)
            np.testing.assert_array_equal(inject_from_voxels(grid, empty, ints, default_value=2**42).numpy(), 2**42)
            self.assertEqual(inject_from_voxels(build_from_voxels(empty), empty, ints).shape, (0,))
            with patch.object(wp, "full", side_effect=AssertionError("unexpected correspondence or default buffer")):
                self.assertEqual(inject_from_voxels(grid, points, wp.empty((2, 0), float, device=device)).shape, (2, 0))
                with self.assertRaisesRegex(ValueError, "one row"):
                    inject_from_voxels(grid, points, values)
                with self.assertRaisesRegex(ValueError, "initial"):
                    inject_from_voxels(grid, empty, ints, initial=values)
                with self.assertRaisesRegex(ValueError, "voxels"):
                    inject_from_voxels(grid, ints, wp.empty((0, 0), float, device=device))
