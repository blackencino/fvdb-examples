# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


class TestSurface(unittest.TestCase):
    def test_disjoint_intervals_and_field_gradient(self):
        for device in wp.get_devices():
            for layout in ("hash", "tree"):
                with self.subTest(device=device, layout=layout):
                    grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device), layout)
                    profile = np.array([1, -1, 1, 1, -1, -1, 1, 1], np.float32)
                    vals = wp.array(np.tile(profile, 64), device=device, requires_grad=True)
                    field = sv.value_field(grid, vals, 1)
                    xy = wp.array([[0, 0], [12, 0]], wp.vec2, device=device)
                    with wp.Tape() as tape:
                        height, slab = sv.surface_height(field, xy, 0, 7)
                        thick = sv.surface_thickness(field, xy, 0, 7)
                    np.testing.assert_array_equal(slab.numpy(), [1, -1])
                    np.testing.assert_allclose(height.numpy(), [5.5, 0])
                    np.testing.assert_allclose(thick.numpy(), [3, 0])
                    tape.backward(grads={height: wp.ones_like(height)})
                    np.testing.assert_allclose(vals.grad.numpy()[:8], [0, 0, 0, 0, 0, -0.25, -0.25, 0])
                    tape.zero()
                    tape.backward(grads={thick: wp.ones_like(thick)})
                    eps = 1e-3
                    perturbed = vals.numpy()
                    perturbed[1] += eps
                    shift = sv.surface_thickness(sv.value_field(grid, wp.array(perturbed, device=device), 1), xy, 0, 7)
                    self.assertAlmostEqual(vals.grad.numpy()[1], (shift.numpy()[0] - 3) / eps, delta=0.001)

    def test_first_contact_at_upper_boundary_and_finite_large_contrast(self):
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device), "tree")
            # Equality at the top descends into the material in the first column.
            # The second enters between +/- 3e38; subtracting these in float32 overflows.
            field = np.ones((8, 8, 8), np.float32)
            field[1, 1, 2:4] = [-1, 0]
            field[3, 2, 2:4] = [-3e38, 3e38]
            signed = sv.value_field(grid, wp.array(field.ravel(), device=device), 1)
            points = wp.array([(1, 1), (3, 2)], dtype=wp.vec2, device=device)
            height, slab = sv.surface_height(signed, points, 2, 3)
            np.testing.assert_array_equal(slab.numpy(), [0, 0])
            np.testing.assert_array_equal(height.numpy(), [3.0, 2.5])
            np.testing.assert_array_equal(sv.surface_thickness(signed, points, 2, 3).numpy(), [1.0, 0.5])

    def test_high_contrast_with_nonzero_isovalue(self):
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device))
            values = np.zeros((8, 8, 8), np.float32)
            values[:, :, 2:4] = [-3e38, 3e38]
            field = sv.value_field(grid, wp.array(values.ravel(), device=device))
            xy = wp.array([[1, 1]], wp.vec2, device=device)
            heights, slab = sv.surface_height(field, xy, 2, 3, level=1e38)
            np.testing.assert_array_equal(slab.numpy(), [0])
            np.testing.assert_allclose(heights.numpy(), [2 + 2 / 3], rtol=2e-7)
            np.testing.assert_allclose(sv.surface_thickness(field, xy, 2, 3, level=1e38).numpy(), [2 / 3], rtol=2e-7)
