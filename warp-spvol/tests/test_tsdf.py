# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

from warp_spvol import Grid, build_from_voxels, integrate_tsdf, voxel_index


@wp.kernel
def _ranks(grid: Grid, coords: wp.array[wp.vec3i], ranks: wp.array[int]):
    i = wp.tid()
    ranks[i] = voxel_index(grid, coords[i])


def _domain(points, layout, device):
    coords = wp.array(points, dtype=wp.vec3i, device=device)
    grid = build_from_voxels(coords, layout)
    ranks = wp.empty(len(coords), int, device=device)
    wp.launch(_ranks, len(coords), [grid, coords], [ranks], device=device)
    return grid, ranks.numpy()


class TestTsdf(unittest.TestCase):
    def test_fuse_two_plane_views(self):
        points = [(0, 0, 1), (1, 0, 3), (0, -1, 4), (-2, 1, 5), (0, 1, 6), (0, 0, 0), (14, 0, 3)]
        intrinsics = [[1, 0, 3], [0, 1, 3], [0, 0, 1]]
        pose = [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, -1], [0, 0, 0, 1]]
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    grid, ranks = _domain(points, layout, device)
                    fill = wp.full(len(points), np.nan, float, device=device)
                    empty = wp.zeros(len(points), float, device=device)
                    values, weights = integrate_tsdf(
                        grid,
                        fill,
                        empty,
                        wp.full((6, 6), 4.0, device=device),
                        voxel_to_camera=np.eye(4),
                        intrinsics=intrinsics,
                        truncation=2.0,
                    )
                    np.testing.assert_allclose(values.numpy()[ranks], [1, 0.5, 0, -0.5, np.nan, np.nan, np.nan])
                    fused, count = integrate_tsdf(
                        grid,
                        values,
                        weights,
                        wp.full((6, 6), 3.25, device=device),
                        voxel_to_camera=pose,
                        intrinsics=intrinsics,
                        truncation=2.0,
                        pixel_weights=wp.full((6, 6), 3.0, device=device),
                    )
                    np.testing.assert_allclose(
                        fused.numpy()[ranks], [1, 0.59375, 0.09375, -0.40625, -0.875, np.nan, np.nan]
                    )
                    np.testing.assert_array_equal(count.numpy()[ranks], [1, 4, 4, 4, 3, 0, 0])
                    np.testing.assert_array_equal(empty.numpy(), 0)
                    np.testing.assert_array_equal(weights.numpy()[ranks], [1, 1, 1, 1, 0, 0, 0])

    def test_sensor_bounds_and_missing_measurements(self):
        xs = [-1, 0, 4, 8, 12, 16, 20, 24, 28, 32, 39, 40]
        depths = [[4, 0, np.nan, np.inf, 4.5, 3.5, 4, 4, 4.5, 3.5]]
        confidence = [[2, 1, 1, 1, 0, -1, np.nan, np.inf, 2, 2]]
        for device in wp.get_devices():
            grid, ranks = _domain([(x, 0, 4) for x in xs], "hash", device)
            prior = wp.full(len(xs), 0.75, device=device)
            weights = wp.full(len(xs), 2.0, device=device)
            values, count = integrate_tsdf(
                grid,
                prior,
                weights,
                wp.array(depths, float, device=device),
                voxel_to_camera=wp.mat44d(np.eye(4)),
                intrinsics=wp.mat33(np.eye(3)),
                truncation=1.0,
                pixel_weights=wp.array(confidence, float, device=device),
            )
            expected = np.full(len(xs), 0.75)
            expected[[1, 9, 10]] = [0.375, 0.625, 0.125]
            np.testing.assert_allclose(values.numpy()[ranks], expected)
            np.testing.assert_array_equal(count.numpy()[ranks], [2, 4, 2, 2, 2, 2, 2, 2, 2, 4, 4, 2])

    def test_off_axis_camera_at_large_index_origin(self):
        # Adjacent X indices above 2**24 must stay distinct in camera Z.
        origin = 2**25
        points = [(origin - 1, 1, 0), (origin, 1, 0), (origin + 1, 1, 0), (origin, 2, 0), (origin, -2, 0)]
        transform = [[0, 0, 1, 0.25], [0, 2, 0, -0.5], [0.25, 0, 0, 2 - origin * 0.25], [0, 0, 0, 1]]
        intrinsics = [[2, 0.5, 1], [0, 2, 1], [0, 0, 1]]
        depth = np.zeros((5, 3), dtype=np.float32)
        depth[2, 1], depth[4, 2] = 2.0, 2.5
        for device in wp.get_devices():
            grid, ranks = _domain(points, "tree", device)
            values, count = integrate_tsdf(
                grid,
                wp.full(5, -0.75, device=device),
                wp.zeros(5, float, device=device),
                wp.array(depth, float, device=device),
                voxel_to_camera=transform,
                intrinsics=intrinsics,
                truncation=1.0,
            )
            np.testing.assert_array_equal(values.numpy()[ranks], [0.25, 0, -0.25, 0.5, -0.75])
            np.testing.assert_array_equal(count.numpy()[ranks], [1, 1, 1, 1, 0])

    def test_multiframe_gradient(self):
        for device in wp.get_devices():
            with self.subTest(device=device):
                self._check_multiframe_gradient(device)

    def _check_multiframe_gradient(self, device):
        points = [(0, 0, 2), (0, 0, 3)]
        theta = np.array([0.1, 0.2, 2.0, 4.0, 3.125, 1.75, 3.375, 2.25])
        grid, ranks = _domain(points, "tree", device)
        order = np.argsort(ranks)
        config = {"voxel_to_camera": np.eye(4), "intrinsics": np.eye(3), "truncation": 2.0}
        v_seed = wp.array(np.array([0.6, -0.9])[order], float, device=device)
        w_seed = wp.array(np.array([0.25, 0.5])[order], float, device=device)

        def inputs(x, grad=False):
            data = [x[:2][order], x[2:4][order], *([[v]] for v in x[4:])]
            return [wp.array(a, float, device=device, requires_grad=grad) for a in data]

        def fuse(v, w, d1, q1, d2, q2):
            v, w = integrate_tsdf(grid, v, w, d1, pixel_weights=q1, **config)
            return integrate_tsdf(grid, v, w, d2, pixel_weights=q2, **config)

        def loss(x):
            v, w = fuse(*inputs(x))
            return float(v.numpy() @ v_seed.numpy() + w.numpy() @ w_seed.numpy())

        args = inputs(theta, True)
        with wp.Tape() as tape:
            values, weights = fuse(*args)
        tape.backward(grads={values: v_seed, weights: w_seed})
        observed = np.concatenate(
            [a.grad.numpy()[ranks] for a in args[:2]] + [a.grad.numpy().ravel() for a in args[2:]]
        )
        eps = 0.005
        expected = [(loss(theta + step) - loss(theta - step)) / (2 * eps) for step in eps * np.eye(len(theta))]
        np.testing.assert_allclose(observed, expected, atol=1.5e-4, rtol=1e-3)

    def test_inputs_and_empty_grid(self):
        for device in wp.get_devices():
            grid = build_from_voxels(wp.empty(0, wp.vec3i, device=device))
            empty = wp.empty(0, float, device=device)
            depth = wp.empty((0, 0), float, device=device)
            args = grid, empty, empty, depth
            options = {"voxel_to_camera": np.eye(4), "intrinsics": np.eye(3), "truncation": 1}
            values, weights = integrate_tsdf(*args, **options)
            self.assertEqual((values.shape, weights.shape), ((0,), (0,)))
            for key, bad in (("voxel_to_camera", np.eye(3)), ("intrinsics", np.zeros((3, 3))), ("truncation", 0)):
                with self.assertRaisesRegex(ValueError, key):
                    integrate_tsdf(*args, **(options | {key: bad}))
            with self.assertRaisesRegex(ValueError, "pixel_weights"):
                integrate_tsdf(*args, pixel_weights=wp.ones((1, 1), float, device=device), **options)
            with self.assertRaisesRegex(ValueError, "tsdf"):
                integrate_tsdf(grid, wp.ones(1, float, device=device), empty, depth, **options)

    def test_first_measurement_prior_weight_derivative(self):
        for device in wp.get_devices():
            grid, ranks = _domain([(0, 0, 2), (1, 0, 2)], "tree", device)
            fill = wp.array(np.array([-0.5, np.nan])[np.argsort(ranks)], float, device=device)
            weights = wp.zeros(2, float, device=device, requires_grad=True)
            depth = wp.full((1, 1), 2.25, device=device)
            with wp.Tape() as tape:
                result, _ = integrate_tsdf(
                    grid,
                    fill,
                    weights,
                    depth,
                    voxel_to_camera=np.eye(4),
                    intrinsics=np.eye(3),
                    truncation=1,
                )
            tape.backward(grads={result: wp.ones(2, float, device=device)})
            np.testing.assert_array_equal(result.numpy(), [0.25, 0.25])
            np.testing.assert_array_equal(weights.grad.numpy()[ranks], [-0.75, 0])
            eps = 1.0e-4
            shifted, _ = integrate_tsdf(
                grid,
                fill,
                wp.full(2, eps, device=device),
                depth,
                voxel_to_camera=np.eye(4),
                intrinsics=np.eye(3),
                truncation=1,
            )
            slope = (shifted.numpy()[ranks[0]] - result.numpy()[ranks[0]]) / eps
            self.assertAlmostEqual(float(slope), float(weights.grad.numpy()[ranks[0]]), delta=3.0e-4)
