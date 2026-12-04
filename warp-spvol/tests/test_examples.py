# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

from warp_spvol.examples.fit_surface import fit
from warp_spvol.examples.inverse_render import recover
from warp_spvol.examples.registration import register


class TestInverseProblems(unittest.TestCase):
    def test_mesh_loss(self):
        for device in wp.get_devices():
            with self.subTest(device=device):
                history, vertices, faces = fit(device)
                radius, volume, derivative = history[-1]
                self.assertLess(abs(volume / 900 - 1), 1e-6)
                self.assertLess(abs(derivative / (4 * np.pi * radius**2) - 1), 0.03)
                edges = np.sort(faces.numpy()[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
                _, counts = np.unique(edges, axis=0, return_counts=True)
                np.testing.assert_array_equal(counts, np.full(len(counts), 2))
                self.assertEqual(len(vertices) - len(counts) + len(faces), 2)

    def test_translation_recovery(self):
        for device in wp.get_devices():
            with self.subTest(device=device):
                truth, estimate, loss = register(device, "hash")
                self.assertLess(loss[-1], loss[0] * 1e-5)
                np.testing.assert_allclose(estimate, truth, atol=0.002)

    def test_depth_camera(self):
        for device in wp.get_devices():
            with self.subTest(device=device):
                truth, estimate, loss, reference, rendered = recover(device)
                self.assertLess(loss[-1], loss[0] * 0.02)
                np.testing.assert_allclose(estimate, truth, atol=0.01)
                self.assertLess(np.mean(np.abs(rendered - reference)), 0.02)
