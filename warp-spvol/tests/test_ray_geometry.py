# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest import mock

import numpy as np
import warp as wp

import warp_spvol as sv


def _replay(grid, xyz, directions, bounds, dtype=wp.vec3d, *, grad=False):
    dev = grid.leaf_coords.device
    o = wp.array(xyz, dtype, device=dev, requires_grad=grad)
    d = wp.array(directions, dtype, device=dev, requires_grad=grad)
    rows = sv.trace_rays(grid, o, d, *bounds)
    with wp.Tape() as tape:
        replay = sv.replay_ray_geometry(rows, o, d, *bounds)
    return o, d, rows, replay, tape


class TestRayGeometry(unittest.TestCase):
    def test_one_voxel_pose_density_and_times(self):
        bounds = ((0, 0, 0), (1, 1, 1))
        for dev in wp.get_devices():
            for lay in ("tree", "hash"):
                grid = sv.build_from_voxels(wp.zeros(1, wp.vec3i, device=dev), lay)
                view = sv.index_map(grid, 0, wp.array([1], int, device=dev))
                for dtype in (wp.vec3, wp.vec3d):
                    o = wp.array([[0.25, 0.5, 0.5]], dtype, device=dev, requires_grad=True)
                    d = wp.array([[2, 0, 0]], dtype, device=dev, requires_grad=True)
                    density = wp.array([-0.5, 2.0], float, device=dev, requires_grad=True)
                    rows = sv.trace_rays(grid, o, d, *bounds)
                    with wp.Tape() as tape:
                        path = sv.replay_ray_geometry(rows, o, d, *bounds)
                        signal = sv.transmission(path, view, density)
                    self.assertEqual(path.ranks.ptr, rows.ranks.ptr)
                    self.assertEqual(path.offsets.ptr, rows.offsets.ptr)
                    np.testing.assert_array_equal(path.times.numpy(), [[0, 0.375]])
                    np.testing.assert_array_equal(path.lengths.numpy(), [0.75])
                    np.testing.assert_array_equal(path.background_lengths.numpy(), [0])
                    tape.backward(grads={signal: wp.ones_like(signal)})
                    expected = np.exp(-1.5)
                    np.testing.assert_allclose(signal.numpy(), [expected], rtol=1e-7)
                    np.testing.assert_allclose(o.grad.numpy(), [[2 * expected, 0, 0]], rtol=2e-6)
                    np.testing.assert_allclose(d.grad.numpy(), 0, atol=1e-14)
                    np.testing.assert_allclose(density.grad.numpy(), [0, -0.75 * expected], rtol=2e-6)
                    tape.zero()
                    tape.backward(grads={path.times: wp.array([[0.0, 1.0]], wp.vec2d, device=dev)})
                    np.testing.assert_allclose(o.grad.numpy(), [[-0.5, 0, 0]], atol=1e-14)
                    np.testing.assert_allclose(d.grad.numpy(), [[-0.1875, 0, 0]], atol=1e-14)

    def test_oblique_rays_alias_background_and_camera_adjoint(self):
        bounds = ((-3, -2, -2), (6, 5, 6))
        cells = np.array(
            [[i, j, k] for i in range(-2, 5) for j in range(-1, 4) for k in range(-1, 5) if (2 * i + j - k) % 4 != 0],
            np.int32,
        )
        xyz = np.array([[-1.35, -0.39, 0.12], [0.32, 2.63, 0.16], [5.24, -0.41, 1.31], [-2.05, 4.26, 4.14]])
        ray = np.array([[1.75, 0.91, 0.47], [0.83, -0.27, 1.12], [-1.06, 0.87, 0.27], [0.13, -0.81, -1.57]])
        move = np.array([[0.4, -0.16, 0.22], [-0.12, 0.31, 0.16], [0.23, -0.14, 0.19], [-0.14, 0.24, -0.09]])
        turn = np.array([[-0.12, 0.17, 0.31], [0.21, -0.42, 0.11], [-0.15, 0.24, 0.35], [0.18, 0.32, -0.11]])
        coeff = np.array([1.1, -0.7, 0.4, 0.6], np.float32)
        rho = np.array([-0.16, 0.31, 0.22], np.float32)
        for dev in wp.get_devices():
            cache = wp.array(cells, wp.vec3i, device=dev)
            for layout in ("tree", "hash"):
                g = sv.build_from_voxels(cache, layout)
                ranks = sv.active_voxels(g).numpy()
                aliases = ((ranks.astype(np.int64) @ [3, 1, -1]) % 3).astype(np.int32)
                ix = sv.index_map(g, 0, wp.array(aliases, int, device=dev))
                o = wp.array(xyz, wp.vec3d, device=dev, requires_grad=True)
                d = wp.array(ray, wp.vec3d, device=dev, requires_grad=True)
                density = wp.array(rho, device=dev)
                saved = sv.trace_rays(g, o, d, *bounds)
                with wp.Tape() as tape:
                    path = sv.replay_ray_geometry(saved, o, d, *bounds)
                    signal = sv.transmission(path, ix, density)
                np.testing.assert_allclose(path.times.numpy(), saved.times.numpy(), rtol=1e-14, atol=2e-15)
                np.testing.assert_allclose(path.lengths.numpy(), saved.lengths.numpy(), rtol=2e-6)
                np.testing.assert_allclose(path.background_lengths.numpy(), saved.background_lengths.numpy(), rtol=2e-6)
                tape.backward(grads={signal: wp.array(coeff, device=dev)})
                est = np.sum(o.grad.numpy() * move) + np.sum(d.grad.numpy() * turn)
                sides = []
                for sign in (-1, 1):
                    eps = 1.0e-3 * sign
                    fresh = sv.trace_rays(
                        g,
                        wp.array(xyz + eps * move, wp.vec3d, device=dev),
                        wp.array(ray + eps * turn, wp.vec3d, device=dev),
                        *bounds,
                    )
                    np.testing.assert_array_equal(fresh.ranks.numpy(), saved.ranks.numpy())
                    sides.append(float(coeff.astype(float) @ sv.transmission(fresh, ix, density).numpy()))
                self.assertAlmostEqual(est, (sides[1] - sides[0]) / 0.002, delta=2.0e-4)
                # Independent row integration includes active ranks aliased to the background.
                trainable = wp.array(rho, device=dev, requires_grad=True)
                with wp.Tape() as density_tape:
                    prediction = sv.transmission(path, ix, trainable)
                density_tape.backward(grads={prediction: wp.array(coeff, device=dev)})
                lengths = np.zeros((len(ray), len(rho)))
                row_ids = aliases[path.ranks.numpy()]
                offsets = path.offsets.numpy()
                np.add.at(lengths, (np.repeat(np.arange(len(ray)), np.diff(offsets)), row_ids), path.lengths.numpy())
                lengths[:, 0] += path.background_lengths.numpy()
                exact = -lengths.T @ (coeff * np.exp(-lengths @ rho))
                np.testing.assert_allclose(trainable.grad.numpy(), exact, rtol=3e-6, atol=3e-7)
                dr = np.array([-0.12, 0.31, 0.17])
                plus = (
                    coeff.astype(float)
                    @ sv.transmission(saved, ix, wp.array(rho + 0.001 * dr, float, device=dev)).numpy()
                )
                minus = (
                    coeff.astype(float)
                    @ sv.transmission(saved, ix, wp.array(rho - 0.001 * dr, float, device=dev)).numpy()
                )
                self.assertAlmostEqual(trainable.grad.numpy() @ dr, (plus - minus) / 0.002, delta=1.5e-4)
                # Each ray has an independent positive parameter-scale degree of freedom.
                np.testing.assert_allclose(np.sum(d.grad.numpy() * ray, axis=1), 0, atol=5.0e-7)

    def test_empty_rays_bounds_scale_and_ties(self):
        bounds = ((-2, -2, -2), (2, 2, 2))
        for dev in wp.get_devices():
            grid = sv.build_blocks(wp.empty(0, wp.vec3i, device=dev))
            o, d, rows, path, tape = _replay(
                grid,
                [[0, 0.5, 0.5], [5, 5, 5], [np.nan, 0, 0], [0, 0, 0]],
                [[1, 1, 0], [1, 0, 0], [1, 0, 0], [0, 0, 0]],
                bounds,
                grad=True,
            )
            np.testing.assert_allclose(path.background_lengths.numpy(), [1.5 * np.sqrt(2), 0, 0, 0], rtol=1e-7)
            tape.backward(grads={path.background_lengths: wp.ones_like(path.background_lengths)})
            np.testing.assert_allclose(o.grad.numpy()[0], [0, -np.sqrt(2), 0], atol=2e-7)
            np.testing.assert_array_equal(o.grad.numpy()[1:], 0)
            self.assertEqual(len(path.times), 0)
            for exponent in (-500, 0, 500):
                scale = 2.0**exponent
                o, d, _, path, tape = _replay(
                    grid, [[0.5, 0.5, 0.5]], [[scale, scale, 1e-300 * scale]], bounds, grad=True
                )
                tape.backward(grads={path.background_lengths: wp.ones_like(path.background_lengths)})
                np.testing.assert_allclose(o.grad.numpy(), [[-np.sqrt(2), 0, 0]], atol=2.0e-7)
                np.testing.assert_allclose(
                    np.array(d.grad.numpy()[0]) * scale, [-0.75 * np.sqrt(2), 0.75 * np.sqrt(2), 0], atol=2.0e-7
                )
            empty = wp.empty(0, wp.vec3d, device=dev)
            with self.assertRaisesRegex(ValueError, "one origin"):
                sv.replay_ray_geometry(rows, empty, empty, *bounds)
            blank = sv.trace_rays(grid, empty, empty, *bounds)
            self.assertEqual(len(sv.replay_ray_geometry(blank, empty, empty, *bounds).background_lengths), 0)

    def test_reject_unrepresentable_device_strides_before_launch(self):
        # Mock only the stride metadata to exercise validation without a large allocation.
        dev = "cpu"
        grid = sv.build_from_voxels(wp.zeros(1, wp.vec3i, device=dev))
        o = wp.zeros(2, wp.vec3d, device=dev)
        d = wp.full(2, wp.vec3d(1, 0, 0), device=dev)
        bounds = (0, 0, 0), (1, 1, 1)
        rows = sv.trace_rays(grid, o, d, *bounds)
        view = sv.index_map(grid, 1)
        density = wp.ones(2, float, device=dev)
        with mock.patch.object(wp, "launch", side_effect=AssertionError("input must be validated before a launch")):
            for array in (o, d):
                with mock.patch.object(array, "strides", (2**31 + 96,)):
                    with self.assertRaisesRegex(ValueError, "byte stride"):
                        sv.trace_rays(grid, o, d, *bounds)
                    with self.assertRaisesRegex(ValueError, "byte stride"):
                        sv.replay_ray_geometry(rows, o, d, *bounds)
            with mock.patch.object(density, "strides", (2**31,)):
                with self.assertRaisesRegex(ValueError, "byte stride"):
                    sv.transmission(rows, view, density)

    def test_signed_lattice_and_small_background_gap(self):
        # A small entry gap can disappear when subtracting total occupied length
        # from a nearly equal box length. A sum over its endpoints retains it.
        h = 2.0**-60
        bounds = ((-1, 0, 0), (4, 1, 1))
        for dev in wp.get_devices():
            for layout in ("tree", "hash"):
                g = sv.build_from_voxels(wp.array([[i, 0, 0] for i in range(4)], wp.vec3i, device=dev), layout)
                o, _, _, p, tape = _replay(g, [[-h, 0.5, 0.5]], [[1, 0, 0]], bounds, grad=True)
                self.assertEqual(p.background_lengths.numpy().item(), h)
                tape.backward(grads={p.background_lengths: wp.ones_like(p.background_lengths)})
                np.testing.assert_array_equal(o.grad.numpy(), [[-1, 0, 0]])
                for last, sign in ((2**31 - 1, 1), (-(2**31), -1)):
                    grid = sv.build_from_voxels(wp.array([[last, 0, 0]], wp.vec3i, device=dev), layout)
                    lo, hi = (last, 0, 0), (last + 1, 1, 1)
                    o, _, _, p, tape = _replay(grid, [[last + 0.5, 0.3, 0.4]], [[sign, 0, 0]], (lo, hi), grad=True)
                    np.testing.assert_array_equal(p.lengths.numpy(), [0.5])
                    tape.backward(grads={p.lengths: wp.ones_like(p.lengths)})
                    np.testing.assert_array_equal(o.grad.numpy(), [[-sign, 0, 0]])
