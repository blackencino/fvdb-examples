# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import itertools
import unittest
from typing import Any

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _sample(field: sv.ValueField, points: wp.array[Any], values: wp.array[float], slopes: wp.array[wp.vec3d]):
    i = wp.tid()
    value, slope = sv.sample_value_with_grad(field, points[i])
    values[i] = value
    slopes[i] = slope


@wp.kernel
def _values(field: sv.ValueField, points: wp.array[wp.vec3d], result: wp.array[float]):
    i = wp.tid()
    result[i] = sv.sample_value(field, points[i])


@wp.kernel
def _normal_loss(field: sv.ValueField, points: wp.array[Any], targets: wp.array[wp.vec3d], loss: wp.array[wp.float64]):
    i = wp.tid()
    value, gradient = sv.sample_value_with_grad(field, points[i])
    wp.atomic_add(loss, 0, wp.float64(0.25) * wp.float64(value) + wp.dot(wp.normalize(gradient), targets[i]))


def _loss(field, points, targets):
    result = wp.zeros(1, wp.float64, device=points.device, requires_grad=True)
    wp.launch(_normal_loss, len(points), [field, points, targets], [result], device=points.device)
    return result


def _polynomial(points):
    x, y, z = points.T
    return x + 0.25 * y + 0.125 * (x + 2) * (y - 1) * (z + 0.5)


def _basis(fraction, corner):
    factors = np.where(corner, fraction, 1 - fraction)
    sign = np.where(corner, 1, -1)
    gradient = np.array([sign[i] * factors[(i + 1) % 3] * factors[(i + 2) % 3] for i in range(3)])
    hessian = np.zeros((3, 3))
    for i, j in itertools.combinations(range(3), 2):
        hessian[i, j] = hessian[j, i] = sign[i] * sign[j] * factors[3 - i - j]
    return np.prod(factors), gradient, hessian


class TestValueGradient(unittest.TestCase):
    def test_triaffine_normal_loss_and_adjoints(self):
        leaves = np.int32([[-1, 0, 0], [0, 0, 0]])
        slots = (8 * leaves[:, None, :] + np.indices((8, 8, 8)).reshape(3, -1).T).reshape(-1, 3)
        store = _polynomial(slots).astype(np.float32)
        xyz = np.array([[-1.625, 2.375, 1.25], [-0.5, 0.875, 4.625], [2.75, 3.5, 2.0]])
        x, y, z = xyz.T
        values = _polynomial(xyz)
        slopes = np.column_stack(
            (1 + 0.125 * (y - 1) * (z + 0.5), 0.25 + 0.125 * (x + 2) * (z + 0.5), 0.125 * (x + 2) * (y - 1))
        )
        targets = np.array([[0.3, -0.5, 0.1], [-0.1, 0.7, 0.4], [0.2, 0.1, -0.6]])
        dpoints = np.zeros_like(xyz)
        dstore = np.zeros(len(slots))
        address = dict(zip(map(tuple, slots), range(len(slots)), strict=True))
        for j, p in enumerate(xyz):
            lo = np.floor(p).astype(int)
            length = np.linalg.norm(slopes[j])
            normal = slopes[j] / length
            seed = (targets[j] - normal * (normal @ targets[j])) / length
            for idx in itertools.product((0, 1), repeat=3):
                w, dw, h = _basis(p - lo, np.array(idx))
                slot = address[tuple(lo + idx)]
                dstore[slot] += w * 0.25 + dw @ seed
                dpoints[j] += store[slot] * (0.25 * dw + h @ seed)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_blocks(wp.array(leaves, wp.vec3i, device=device), layout)
                for dtype in (wp.vec3, wp.vec3d):
                    with self.subTest(device=str(device), layout=layout, dtype=dtype):
                        payload = wp.array(store, device=device, requires_grad=True)
                        field = sv.value_field(grid, payload)
                        points = wp.array(xyz, dtype, device=device, requires_grad=True)
                        v = wp.empty(len(xyz), float, device=device)
                        g = wp.empty(len(xyz), wp.vec3d, device=device)
                        wp.launch(_sample, len(xyz), [field, points], [v, g], device=device)
                        np.testing.assert_array_equal(v.numpy(), values)
                        np.testing.assert_array_equal(g.numpy(), slopes)
                        vec = wp.array(targets, wp.vec3d, device=device)

                        with wp.Tape() as tape:
                            total = _loss(field, points, vec)
                        tape.backward(loss=total)
                        np.testing.assert_allclose(payload.grad.numpy(), dstore, rtol=3e-6, atol=2e-8)
                        np.testing.assert_allclose(points.grad.numpy(), dpoints, rtol=3e-6, atol=2e-8)
                        # Move within the chosen cell for this independent numerical adjoint.
                        direction = np.array([[0.25, -0.3, 0.12], [-0.1, 0.2, 0.1], [0.3, -0.17, 0.0]])
                        perturb = np.random.default_rng(279).uniform(-0.7, 0.7, len(store)).astype("f")
                        delta = 0.002
                        sides = [
                            _loss(
                                sv.value_field(grid, wp.array(store + sign * delta * perturb, device=device)),
                                wp.array(xyz + sign * delta * direction, dtype, device=device),
                                vec,
                            ).numpy()[0]
                            for sign in (-1, 1)
                        ]
                        np.testing.assert_allclose(
                            (sides[1] - sides[0]) / (2 * delta),
                            np.sum(dpoints * direction) + dstore @ perturb,
                            rtol=3e-4,
                            atol=5e-5,
                        )

    def test_signed_masks_knots_and_lattice_limits(self):
        leaves = np.int32([[-268435456, 0, 0], [-1, 0, 0], [0, 0, 0], [2097152, 0, 0], [268435455, 0, 0]])
        maximum = float(np.finfo(np.float32).max)
        store = np.full((len(leaves), 8, 8, 8), 2.0, np.float32)
        store[2] = np.arange(8)[:, None, None] ** 2
        store[3] = maximum
        store[3, 0] = -maximum
        active = np.zeros_like(store, dtype=bool)
        active[:, :, :2, :2] = True
        active[1] = False
        store[~active] = np.nan
        query = np.asarray(
            [
                [-2147483648.5, 0.5, 0.25],
                [-2147483649.0, 0.5, 0.25],
                [-1.5, 0.5, 0.25],
                [-0.25, 0.5, 0.25],
                [0, 0.5, 0.25],
                [1.0, 0.5, 0.25],
                [16777216.5, 0.5, 0.25],
                [2147483647.5, 0.5, 0.25],
                [2147483648.0, 0.5, 0.25],
                [np.nan, 0, 0],
                [np.inf, 0, 0],
                [100, 0.5, 0.25],
            ]
        )
        expected_values = [3, 4, -4, -1, 0, 1, 0, 3, 4, 4, 4, 4]
        dx = [-2, -2, 0, 4, 1, 3, 2 * maximum, 2, 0, 0, 0, 0]
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                g = sv.build_grid(
                    wp.array(leaves, wp.vec3i, device=device), wp.array(active.ravel(), device=device), layout
                )
                f = sv.value_field(
                    g,
                    wp.array(store.ravel(), device=device),
                    4.0,
                    tile_origin=(-1, 0, 0),
                    tile_shape=(1, 1, 1),
                    tile_signs=wp.array([-1], wp.int8, device=device),
                )
                p = wp.array(query, wp.vec3d, device=device)
                v = wp.empty(len(p), float, device=device)
                grad = wp.empty(len(p), wp.vec3d, device=device)
                wp.launch(_sample, len(p), [f, p], [v, grad], device=device)
                np.testing.assert_array_equal(v.numpy(), expected_values)
                np.testing.assert_array_equal(grad.numpy(), np.column_stack([dx, np.zeros((len(p), 2))]))

    def test_double_fraction_and_small_derivative_of_large_faces(self):
        local = np.indices((8, 8, 8), dtype=np.int32).reshape(3, -1).T
        x, y, _ = local.T
        # The double position is within a float32 ulp of the next y cell.
        cases = [(x * (1 - y), [0.5, 1 - 2.0**-28, 0.25], 2.0**-29, [2.0**-28, -0.5, 0.0])]
        large = 2.0**100
        for axis in range(3):
            other = (axis + 1) % 3
            data = np.where(local[:, other] == 0, large, 1 + local[:, axis])
            slope = np.zeros(3)
            slope[axis], slope[other] = 0.5, 1.5 - large
            cases.append((data, [0.5] * 3, large / 2, slope))
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device))
            for values, point, expected_value, expected_slope in cases:
                f = sv.value_field(grid, wp.array(values, float, device=device))
                p = wp.array([point], wp.vec3d, device=device)
                v = wp.empty(1, float, device=device)
                slope = wp.empty(1, wp.vec3d, device=device)
                wp.launch(_sample, 1, [f, p], [v, slope], device=device)
                self.assertEqual(float(v.numpy()[0]), expected_value)
                np.testing.assert_array_equal(slope.numpy()[0], expected_slope)
                wp.launch(_values, 1, [f, p], [v], device=device)
                self.assertEqual(float(v.numpy()[0]), expected_value)

    def test_mixed_inactive_signs_and_exact_nonfinite_endpoint(self):
        base = np.array([2, 3, 1])
        frac = np.array([0.125, 0.625, 0.5])
        corners = np.array(list(itertools.product((0, 1), repeat=3)))
        slots = (base + corners) @ np.array([64, 8, 1])
        live = np.array([True, False, False, False, True, False, False, True])
        values = np.array([1.25, -4, 4, -4, -2, 4, 4, 3.5])
        payload = np.full(512, np.nan, np.float32)
        payload[slots[live]] = values[live]
        mask = np.zeros(512, bool)
        mask[slots[live]] = True
        signs = np.zeros(16, np.uint32)
        for slot in slots[~live & (values < 0)]:
            signs[slot // 32] |= np.uint32(1) << np.uint32(slot % 32)
        w, dw, _ = zip(*[_basis(frac, c) for c in corners], strict=True)
        expected = values @ np.asarray(dw)
        target = np.array([0.3, -0.5, 0.7])
        normal = expected / np.linalg.norm(expected)
        seed = (target - normal * (normal @ target)) / np.linalg.norm(expected)
        dstore = np.zeros(512)
        dstore[slots[live]] = (np.asarray(w) * 0.25 + np.asarray(dw) @ seed)[live]
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_grid(wp.zeros(1, wp.vec3i, device=device), wp.array(mask, device=device), layout)
                data = wp.array(payload, device=device, requires_grad=True)
                field = sv.value_field(grid, data, 4.0)
                field._negative_slots = wp.array(signs, device=device)
                p = wp.array([base + frac], wp.vec3d, device=device)
                v = wp.empty(1, float, device=device)
                g = wp.empty(1, wp.vec3d, device=device)
                wp.launch(_sample, 1, [field, p], [v, g], device=device)
                self.assertEqual(v.numpy()[0], values @ w)
                np.testing.assert_array_equal(g.numpy()[0], expected)
                with wp.Tape() as tape:
                    loss = _loss(field, p, wp.array([target], wp.vec3d, device=device))
                tape.backward(loss=loss)
                np.testing.assert_allclose(data.grad.numpy(), dstore, rtol=4e-6, atol=1e-8)
                # At an exact knot, nonfinite zero-weight neighbors do not affect the scalar.
                field = sv.value_field(grid, data, float("inf"))
                knot = wp.array([base], wp.vec3d, device=device)
                wp.launch(_sample, 1, [field, knot], [v, g], device=device)
                self.assertEqual(v.numpy()[0], payload[slots[0]])
