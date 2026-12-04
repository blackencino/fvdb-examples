# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest
from functools import partial

import numpy as np
import warp as wp

from warp_spvol.examples import inverse


class TestInverse(unittest.TestCase):
    def test_parameter_recovery(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                for problem in inverse.PROBLEMS.values():
                    with self.subTest(device=device, layout=layout, problem=problem.__name__):
                        truth, fit, history = inverse.fit(problem, device, layout)
                        np.testing.assert_allclose(fit, truth, atol=2e-5, rtol=2e-5)
                        self.assertLess(history[-1], 2e-6)
                        self.assertLess(history[-1], history[0] * 1e-4)

    def test_jacobian_against_finite_differences(self):
        for device in wp.get_devices():
            for problem in inverse.PROBLEMS.values():
                with self.subTest(device=device, problem=problem.__name__):
                    simulate, _, guess, _ = problem(device)
                    _, jacobian = inverse.linearize(simulate, guess, device)
                    for i, axis in enumerate(np.eye(len(guess), dtype=np.float32)):
                        shift = axis * 0.001
                        plus = simulate(wp.array(guess + shift, device=device)).numpy()
                        minus = simulate(wp.array(guess - shift, device=device)).numpy()
                        np.testing.assert_allclose(jacobian[:, i], (plus - minus) / 0.002, rtol=0.002, atol=3e-4)

    def test_front_samples_leave_rear_deformation_unobserved(self):
        for device in wp.get_devices():
            problem = partial(inverse.shear, include_rear=False)
            simulate, _, guess, _ = problem(device)
            _, jacobian = inverse.linearize(simulate, guess, device)
            np.testing.assert_array_equal(jacobian[:, 2], 0)
            self.assertEqual(np.linalg.matrix_rank(jacobian), 2)
            truth, estimate, _ = inverse.fit(problem, device)
            np.testing.assert_allclose(estimate[:2], truth[:2], rtol=2e-5, atol=2e-5)
            self.assertEqual(estimate[2], guess[2])
