# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol.examples.surface_observations import surface_observation_loss


class TestSurfaceObservations(unittest.TestCase):
    def test_plane_loss_and_adjoints(self):
        # The plane moves in -x for a uniform positive increment to its samples.
        positions = [[3.43, 2.17, 3.18], [3.05, 4.85, 1.21], [6.5, 2.4, 2.7], [3.25, -0.4, 4.2]]
        expected = [0.18**2, 0.20**2, 1.0, 0.4**2]
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    grid = sv.build_blocks(wp.array([[0, 0, 0]], dtype=wp.vec3i, device=device), layout)
                    x = np.indices((8, 8, 8), dtype=np.float32)[0].ravel()
                    values = wp.array(x - 3.25, device=device, requires_grad=True)
                    points = wp.array(positions, wp.vec3, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        losses = surface_observation_loss(grid, values, points)
                    seeds = wp.ones(len(points), dtype=wp.float64, device=device)
                    tape.backward(grads={losses: seeds})
                    np.testing.assert_allclose(losses.numpy(), expected, atol=1.0e-7)
                    np.testing.assert_allclose(
                        points.grad.numpy(), [[0.36, 0, 0], [-0.4, 0, 0], [0, 0, 0], [0, -0.8, 0]], atol=4.0e-6
                    )
                    self.assertAlmostEqual(float(values.grad.numpy().sum()), -0.04, places=5)
                    self.assertEqual(len(surface_observation_loss(grid, values, points[:0])), 0)

    def test_rounded_mesh_at_large_coordinates(self):
        offsets = np.indices((2, 2, 2), dtype=np.int32).reshape(3, -1).T
        for device in wp.get_devices():
            for x in (2**26 + 4, -(2**26) - 5):
                with self.subTest(device=device, x=x):
                    ijk = offsets + np.array([x, 0, 0], np.int32)
                    grid = sv.build_from_voxels(wp.array(ijk, wp.vec3i, device=device))
                    data = sv.active_voxels(grid).numpy()[:, 1].astype(np.float32) - 0.5
                    q = wp.array([[np.copysign(2**26, x), 0.75, 0.25]], wp.vec3, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        loss = surface_observation_loss(grid, wp.array(data, device=device), q)
                    tape.backward(grads={loss: wp.ones(1, wp.float64, device=device)})
                    np.testing.assert_allclose(loss.numpy(), [0.0625], atol=1e-7)
                    np.testing.assert_allclose(q.grad.numpy(), [[0, 0.5, 0]], atol=1e-6)

    def test_absent_surface(self):
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.empty(0, wp.vec3i, device=device))
            points = wp.array([[0, 0, 0]], wp.vec3, device=device, requires_grad=True)
            with wp.Tape() as tape:
                loss = surface_observation_loss(grid, wp.empty(0, float, device=device), points)
            tape.backward(grads={loss: wp.ones(1, wp.float64, device=device)})
            np.testing.assert_array_equal(loss.numpy(), [1.0])
            np.testing.assert_array_equal(points.grad.numpy(), [[0.0, 0.0, 0.0]])
