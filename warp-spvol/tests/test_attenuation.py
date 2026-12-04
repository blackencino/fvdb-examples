# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

from warp_spvol.examples import fit_attenuation as app
from warp_spvol.examples._scene import carved_solid


class TestAttenuationFit(unittest.TestCase):
    def test_transmission_parameter_gradient(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=str(device), layout=layout):
                    scene = app.prepare(carved_solid(device, layout), 14)
                    with self.assertRaisesRegex(ValueError, "two float32"):
                        app.project(scene, wp.ones(1, float, device=device))
                    p = np.log([0.31, 1.87]).astype(np.float32)
                    x = wp.array(p, device=device, requires_grad=True)
                    target = app.project(scene, wp.array(np.log([0.45, 2.25]), float, device=device))
                    loss = wp.zeros(1, float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        image = app.project(scene, x)
                        wp.launch(app._loss, len(image), [image, target], [loss], device=device)
                    tape.backward(loss=loss)
                    actual = x.grad.numpy()
                    for k in range(2):
                        d = np.eye(2, dtype=np.float32)[k] * 0.001
                        costs = []
                        for delta in (d, -d):
                            image = app.project(scene, wp.array(p + delta, device=device))
                            costs.append(np.square(image.numpy().astype(float) - target.numpy()).mean())
                        self.assertAlmostEqual(actual[k], (costs[0] - costs[1]) / 0.002, delta=2e-6)

    def test_identify_material_from_two_views(self):
        p, losses, reference, fitted = app.recover(carved_solid("cpu", "hash"), 24, steps=640)
        self.assertLess(losses[-1], losses[0] * 1e-5)
        np.testing.assert_allclose(p, [0.45, 2.25], rtol=0.008)
        np.testing.assert_allclose(fitted, reference, atol=0.003)
