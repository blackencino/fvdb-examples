# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.func
def _pattern(p: wp.vec3i):
    if p[0] < 0:
        return 1.5
    if ((p[0] ^ p[1] ^ p[2]) & 3) == 0:
        return float(p[0] - 2 * p[1] + p[2]) * 0.25
    return -3.5


@wp.func
def _linear(p: wp.vec3i, weights: wp.array2d[float]):
    return weights[0, 0] + float(p[0]) * weights[0, 1]


@wp.func
def _varying(p: wp.vec3i):
    if (p[0] & 7) == 7 and (p[1] & 7) == 7 and (p[2] & 7) == 7:
        return 2.0
    return 1.0


@wp.func
def _nonfinite(p: wp.vec3i, values: wp.array[float]):
    return values[p[2] + 1]


@wp.kernel
def _query(field: sv.ValueField, sites: wp.array[wp.vec3i], result: wp.array[float]):
    i = wp.tid()
    result[i] = sv.read_value(field, sites[i])


class TestProcedural(unittest.TestCase):
    def test_bounds_and_active_values(self):
        keys = np.indices((30, 17, 22)).reshape(3, -1).T.astype(np.int32) - [14, 5, 10]
        x, y, z = keys.T
        inside = (x >= -9) & (x <= 13) & (y >= -3) & (y <= 10) & (z >= -8) & (z <= 9)
        pattern = np.where(x < 0, 1.5, np.where(((x ^ y ^ z) & 3) == 0, (x - 2 * y + z) * 0.25, -3.5))
        expected = np.where(inside, pattern, -3.5)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                field = sv.field_from_function(
                    _pattern, (-9, -3, -8), (13, 10, 9), background=-3.5, layout=layout, device=device
                )
                sites = wp.array(keys, wp.vec3i, device=device)
                result = wp.empty(len(keys), float, device=device)
                wp.launch(_query, len(keys), [field, sites, result], device=device)
                np.testing.assert_array_equal(result.numpy(), expected)
                self.assertEqual(
                    set(map(tuple, sv.active_voxels(field.grid).numpy())), set(map(tuple, keys[expected != -3.5]))
                )
                sv.validate_grid(field.grid)
                # A single outlier at the final slot of an otherwise constant full block.
                outlier = sv.field_from_function(_varying, (-8, 0, 0), (-1, 7, 7), layout=layout, device=device)
                np.testing.assert_array_equal(outlier.values.numpy(), [1] * 511 + [2])
                self.assertEqual(outlier.grid.active_count, 512)

    def test_parameter_gradient_and_background_equality(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                # A noncontiguous parameter view with offset and slope in its first row.
                base = wp.array([[0.0, 99.0, 2.0, 99.0]], float, device=device, requires_grad=True)
                params = base[:, ::2]
                keys = [(x, 0, 0) for x in range(-3, 4)]
                sites = wp.array(keys, wp.vec3i, device=device)
                output = wp.empty(len(keys), float, device=device, requires_grad=True)
                with wp.Tape() as tape:
                    field = sv.field_from_function(_linear, (-2, 0, 0), (3, 0, 0), parameters=params, layout=layout)
                    wp.launch(_query, len(keys), [field, sites, output], device=device)
                np.testing.assert_array_equal(output.numpy(), [0, -4, -2, 0, 2, 4, 6])
                self.assertEqual(field.grid.active_count, 5)
                tape.backward(grads={output: wp.ones_like(output)})
                np.testing.assert_array_equal(base.grad.numpy(), [[5, 0, 3, 0]])
                # Exclude x=0, where membership changes with an offset perturbation.
                for column, expected in enumerate((5.0, 3.0)):
                    losses = []
                    for delta in (-0.015625, 0.015625):
                        perturb = np.float32([[0, 2]])
                        perturb[0, column] += delta
                        field = sv.field_from_function(
                            _linear,
                            (-2, 0, 0),
                            (3, 0, 0),
                            parameters=wp.array(perturb, device=device),
                            layout=layout,
                        )
                        wp.launch(_query, len(keys), [field, sites, output], device=device)
                        losses.append(output.numpy()[[1, 2, 4, 5, 6]].sum())
                    self.assertEqual((losses[1] - losses[0]) / 0.03125, expected)

    def test_nonfinite_background_empty_and_extreme(self):
        for device in wp.get_devices():
            vals = wp.array([float("nan"), float("inf"), -0.0], float, device=device)
            for bg, count in [(float("nan"), 3), (float("inf"), 2), (-0.0, 2)]:
                field = sv.field_from_function(_nonfinite, (1, 0, -1), (1, 0, 1), parameters=vals, background=bg)
                self.assertEqual(field.grid.active_count, count)
                pts = wp.array([(1, 0, z) for z in range(-2, 3)], wp.vec3i, device=device)
                out = wp.empty(5, float, device=device)
                wp.launch(_query, 5, [field, pts, out], device=device)
                np.testing.assert_array_equal(out.numpy(), [bg, np.nan, np.inf, -0.0, bg])
            inverted = sv.field_from_function(_varying, (-(2**31), 1, 0), (2**31 - 1, 0, 0), device=device)
            self.assertEqual(len(inverted.values), 0)
            for x in (-(2**31), 2**31 - 1):
                empty = sv.field_from_function(_varying, (x, -1, -2), (x, -2, -2), device=device)
                self.assertEqual(len(empty.values), 0)
                one = sv.field_from_function(_varying, (x, -1, -2), (x, -1, -2), device=device)
                np.testing.assert_array_equal(sv.active_voxels(one.grid).numpy(), [[x, -1, -2]])
                equal = sv.field_from_function(_varying, (x, -1, -2), (x, -1, -2), background=1, device=device)
                self.assertEqual(len(equal.values), 0)

    def test_invalid(self):
        for lo, hi in [((0, 0), (0, 0, 0)), ((0, 0, 0), (2**31, 0, 0)), ((0, 0, 0), (2**20, 1024, 2))]:
            with self.assertRaises(ValueError):
                sv.field_from_function(_varying, lo, hi)
        with self.assertRaisesRegex(TypeError, "@wp.func"):
            sv.field_from_function(lambda p: 1.0, (0,) * 3, (0,) * 3)
        with self.assertRaisesRegex(TypeError, "array"):
            sv.field_from_function(_linear, (0,) * 3, (0,) * 3, parameters=[1, 2])
