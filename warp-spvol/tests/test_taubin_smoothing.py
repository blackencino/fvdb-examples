# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest
from functools import partial

import numpy as np
import warp as wp

import warp_spvol as sv


def _neighbors(points):
    rank = {tuple(p): i for i, p in enumerate(points)}
    axes = np.eye(3, dtype=np.int64)
    return np.array([[rank.get(tuple(p + d), -1) for a in axes for d in (-a, a)] for p in points])


def _reference(points, values, band, cycles):
    neighbors = _neighbors(points)
    for _ in range(cycles):
        for weight in (0.5, -0.53):
            missing = np.where(values < 0, -band, band)
            mean = np.where(neighbors >= 0, values[neighbors], missing[:, None]).mean(axis=1)
            values = values + weight * (mean - values)
    return values


def _march_reference(points, values, band, h, steps, order, smooth):
    neighbors = _neighbors(points)

    def faces(u, sign):
        return np.where(neighbors >= 0, u[neighbors], np.where(sign < 0, -band, band)[:, None])

    def march(u, count):
        border = faces(u, u)
        grad = (border[:, 1::2] - border[:, ::2]) / (2 * h)
        sign = u / np.sqrt(u * u + np.sum(grad * grad, axis=1) * h * h + 1.0e-12)

        def increment(v):
            around = faces(v, sign)
            pair = np.where(
                sign[:, None, None] > 0,
                v[:, None, None] - around.reshape(-1, 3, 2),
                around.reshape(-1, 3, 2) - v[:, None, None],
            )
            upwind = np.maximum(np.max(pair, axis=2), 0)
            return 0.4 * h * sign * (1 - np.linalg.norm(upwind, axis=1) / h)

        for _ in range(count):
            k = increment(u)
            a = np.clip(u + k, -band, band)
            if order == 1:
                u = a
            elif order == 2:
                u = np.clip(u + 0.5 * (k + increment(a)), -band, band)
            else:
                b = np.clip(0.75 * u + 0.25 * (a + increment(a)), -band, band)
                u = np.clip(u / 3 + (2 / 3) * (b + increment(b)), -band, band)
        return u

    result = march(values, steps)
    if smooth:
        result = march(_reference(points, result, band, smooth), max(4, smooth))
    return result


class TestTaubinSmoothing(unittest.TestCase):
    def test_redistance_stages_and_adjoint(self):
        rng = np.random.default_rng(26182)
        xyz = np.indices((6, 4, 4), dtype=np.int32).reshape(3, -1).T - (2, 8, 3)
        xyz = xyz[rng.random(len(xyz)) < 0.73]
        for dev in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_from_voxels(wp.array(xyz, wp.vec3i, device=dev), layout)
                points = sv.active_voxels(grid).numpy()
                a = rng.uniform(-2.8, 2.8, len(points))
                seed, direction = rng.normal(size=(2, len(points)))
                raw = wp.array(np.repeat(a, 2), wp.float64, device=dev)
                u = raw[::2]
                u.requires_grad = True
                for order in (1, 2, 3):
                    for smooth in (0, 2):
                        with self.subTest(dev=dev, layout=layout, order=order, smooth=smooth):
                            eps = 1.0e-6

                            oracle = partial(
                                _march_reference, points, band=2.0, h=0.75, steps=2, order=order, smooth=smooth
                            )

                            with wp.Tape() as tape:
                                result = sv.redistance(
                                    grid, u, 2.0, voxel_size=0.75, iterations=2, order=order, smooth=smooth
                                )
                            tape.backward(grads={result: wp.array(seed, wp.float64, device=dev)})
                            np.testing.assert_allclose(result.numpy(), oracle(a), rtol=2.0e-14, atol=5.0e-14)
                            derivative = seed @ (oracle(a + eps * direction) - oracle(a - eps * direction)) / (2 * eps)
                            self.assertAlmostEqual(u.grad.numpy() @ direction, derivative, delta=3.0e-7)
                            u.grad.zero_()

    def test_redistance_plane_large_scales_and_validation(self):
        for dev in wp.get_devices():
            grid = sv.build_box((-3, -3, -3), (3, 3, 3), device=dev)
            points = sv.active_voxels(grid).numpy()
            interior = np.max(np.abs(points), axis=1) <= 1
            plane = wp.array(0.5 * (points[:, 0] + 0.25), wp.float64, device=dev)
            np.testing.assert_array_equal(
                sv.redistance(grid, plane, 5.0, voxel_size=0.5, iterations=1, order=2).numpy()[interior],
                plane.numpy()[interior],
            )
            isolated = sv.build_from_voxels(wp.array([[0, 0, 0], [3, 4, 5]], wp.vec3i, device=dev))
            zero = wp.zeros(2, wp.float64, device=dev, requires_grad=True)
            with wp.Tape() as tape:
                frozen = sv.redistance(isolated, zero, 1.5, voxel_size=0.375, iterations=1, order=1)
            tape.backward(grads={frozen: wp.ones_like(frozen)})
            np.testing.assert_array_equal(frozen.numpy(), 0.0)
            np.testing.assert_allclose(zero.grad.numpy(), 1 + 0.4 * 0.375 / 1e-6)
            for dtype, width in ((wp.float32, float(np.finfo(np.float32).max)), (wp.float64, np.finfo(np.float64).max)):
                large = wp.array([-0.5 * width, 0.5 * width], dtype, device=dev, requires_grad=True)
                with wp.Tape() as tape:
                    result = sv.redistance(isolated, large, width, voxel_size=0.25 * width, iterations=1, order=1)
                tape.backward(grads={result: wp.ones_like(result)})
                actual = result.numpy()
                np.testing.assert_allclose(actual / width, [-0.6, 0.6], atol=1.0e-6)
                np.testing.assert_allclose(large.grad.numpy(), 1.0, atol=1.0e-6)
                tiny = np.finfo(actual.dtype).smallest_subnormal
                clipped = sv.redistance(isolated, large, tiny, iterations=1, order=1)
                np.testing.assert_array_equal(clipped.numpy(), [-tiny, tiny])
            empty = sv.build_from_voxels(wp.empty(0, wp.vec3i, device=dev))
            self.assertEqual(len(sv.redistance(empty, plane[:0], 1.0)), 0)
            for kwargs in ({"voxel_size": 0}, {"voxel_size": np.inf}, {"order": 4}, {"smooth": -1}, {"iterations": 0}):
                with self.assertRaises(ValueError):
                    sv.redistance(grid, plane, 1.0, **kwargs)

    def test_mixed_signs_strides_and_adjoint(self):
        rng = np.random.default_rng(491)
        xyz = np.indices((5, 7, 6), dtype=np.int32).reshape(3, -1).T - (2, 8, 3)
        xyz = np.vstack([xyz[rng.random(len(xyz)) < 0.71], [[-(2**31), 0, 0], [2**31 - 1, 0, 0]]])
        for dev in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_from_voxels(wp.array(xyz, wp.vec3i, device=dev), layout)
                points = sv.active_voxels(grid).numpy()
                a = rng.uniform(-2.75, 2.75, size=len(points))
                seed, direction = rng.normal(size=(2, len(a)))
                h = 1.0e-6
                fd = (
                    seed @ (_reference(points, a + h * direction, 3, 3) - _reference(points, a - h * direction, 3, 3))
                ) / (2 * h)
                for dtype, tol in ((wp.float64, 2e-8), (wp.float32, 2e-5)):
                    with self.subTest(dev=dev, layout=layout, dtype=dtype):
                        storage = wp.array(np.repeat(a, 2), dtype, device=dev)
                        data = storage[::2]
                        data.requires_grad = True
                        with wp.Tape() as tape:
                            filtered = sv.taubin_smooth(grid, data, 3, iterations=3)
                        tape.backward(grads={filtered: wp.array(seed, dtype, device=dev)})
                        np.testing.assert_allclose(filtered.numpy(), _reference(points, a, 3, 3), atol=tol, rtol=0)
                        self.assertAlmostEqual(data.grad.numpy() @ direction, fd, delta=tol)

    def test_isolated_zero_boundary_and_empty(self):
        for dev in wp.get_devices():
            grid = sv.build_from_voxels(wp.array([[0, 0, 0], [7, 0, 0], [15, 0, 0]], wp.vec3i, device=dev))
            data = wp.array([0.0, -3.0, 3.0], wp.float64, device=dev)
            np.testing.assert_allclose(sv.taubin_smooth(grid, data, 3).numpy(), [0.705, -3.0, 3.0], atol=1e-15)
            self.assertIs(sv.taubin_smooth(grid, data, 3, iterations=0), data)
            empty = sv.build_from_voxels(wp.empty(0, wp.vec3i, device=dev))
            self.assertEqual(len(sv.taubin_smooth(empty, data[:0], 3)), 0)
            for width in (0, -1, np.inf, np.nan):
                with self.assertRaisesRegex(ValueError, "half_width"):
                    sv.taubin_smooth(grid, data, width)
            with self.assertRaisesRegex(ValueError, "iterations"):
                sv.taubin_smooth(grid, data, 3, -1)
            with self.assertRaisesRegex(ValueError, "one float"):
                sv.taubin_smooth(grid, data[:2], 3)

    def test_finite_large_constant_and_derivative(self):
        for dev in wp.get_devices():
            grid = sv.build_from_voxels(wp.array([[0, 0, 0], [3, 4, 5]], wp.vec3i, device=dev))
            for dtype, width in ((wp.float32, float(np.finfo(np.float32).max)), (wp.float64, np.finfo(np.float64).max)):
                data = wp.array([-width, width], dtype, device=dev, requires_grad=True)
                with wp.Tape() as tape:
                    filtered = sv.taubin_smooth(grid, data, width)
                tape.backward(grads={filtered: wp.ones_like(filtered)})
                np.testing.assert_array_equal(filtered.numpy(), data.numpy())
                adjoint = data.grad.numpy()
                np.testing.assert_allclose(adjoint, 0.5 * 1.53, rtol=8 * np.finfo(adjoint.dtype).eps)
