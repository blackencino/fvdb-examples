# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

from warp_spvol.examples.calibrate_depth import SphereScan, fit


class TestCalibrateDepth(unittest.TestCase):
    def test_depth_to_mesh_gradient_and_bias_fit(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    scan = SphereScan(device, layout)
                    self.assertGreater(scan.grid.active_count, 0)
                    self.assertLess(scan.grid.active_count, len(scan.grid.leaf_coords) * 512)
                    self.assertGreater(scan.count.numpy().min(), 0)
                    scan.depth.requires_grad = True
                    bias = wp.zeros(1, float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        loss, vertices, faces, keys = scan.reconstruct(bias)
                    tape.backward(loss=loss)
                    h = 2.0**-12
                    losses = []
                    for delta in (-h, h):
                        _, v, f, k = scan.reconstruct(wp.array([delta], float, device=device))
                        # Both finite differences stay in the same marching-cubes cases.
                        np.testing.assert_array_equal(k.numpy(), keys.numpy())
                        np.testing.assert_array_equal(f.numpy(), faces.numpy())
                        radius = np.linalg.norm(v.numpy().astype(np.float64) - scan.center, axis=1)
                        losses.append(0.5 * np.mean((radius - scan.radius) ** 2))
                    self.assertAlmostEqual(bias.grad.numpy()[0], (losses[1] - losses[0]) / (2 * h), delta=0.00012)
                    image_gradient = scan.depth.grad.numpy()
                    np.testing.assert_allclose(image_gradient.sum(dtype=np.float64), bias.grad.numpy()[0], rtol=2e-5)
                    pixel = np.unravel_index(np.abs(image_gradient).argmax(), image_gradient.shape)
                    original = scan.depth
                    data = original.numpy()
                    pixel_losses = []
                    for delta in (-h, h):
                        changed = data.copy()
                        changed[pixel] += delta
                        scan.depth = wp.array(changed, device=device)
                        _, v, f, k = scan.reconstruct(wp.zeros(1, float, device=device))
                        np.testing.assert_array_equal(k.numpy(), keys.numpy())
                        np.testing.assert_array_equal(f.numpy(), faces.numpy())
                        radii = np.linalg.norm(v.numpy().astype(np.float64) - scan.center, axis=1)
                        pixel_losses.append(0.5 * np.mean((radii - scan.radius) ** 2))
                    np.testing.assert_allclose(
                        image_gradient[pixel], (pixel_losses[1] - pixel_losses[0]) / (2 * h), rtol=0.015
                    )
                    scan.depth = original
                    scan.depth.requires_grad = False
                    history, vertices, faces = fit(scan)
                    self.assertLess(abs(history[-1][0] + 0.22), 0.02)
                    self.assertLess(history[-1][1], history[0][1] / 20)
                    v, f = vertices.numpy().astype(np.float64), faces.numpy()
                    edges = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
                    unique, counts = np.unique(edges, axis=0, return_counts=True)
                    np.testing.assert_array_equal(counts, 2)
                    self.assertEqual(len(v) - len(unique) + len(f), 2)
                    a, b, c = v[f].transpose(1, 0, 2)
                    volume = abs(np.sum(a * np.cross(b, c)) / 6)
                    expected = 4 * np.pi * scan.radius**3 / 3
                    self.assertLess(abs(volume / expected - 1), 0.02)
