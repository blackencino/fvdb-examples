# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _evaluate(
    field: sv.ValueField,
    points: wp.array[wp.vec3i],
    left: wp.array[wp.vec3d],
    right: wp.array[wp.vec3d],
    norms: wp.array[wp.vec2d],
):
    i = wp.tid()
    a, b = sv.weno5_derivatives(field, points[i])
    left[i] = a
    right[i] = b
    norms[i] = wp.vec2d(sv.godunov_norm_squared(a, b, True), sv.godunov_norm_squared(a, b, False))


def _reference(line):
    a, b, c, d, e = np.diff(np.asarray(line, np.longdouble))[:5]
    smooth = np.array([a - 2 * b + c, b - 2 * c + d, c - 2 * d + e])
    first = np.array([a - 4 * b + 3 * c, b - d, 3 * c - 4 * d + e])
    weights = np.array([1, 6, 3]) / (np.longdouble(1e-6) + 13 * smooth**2 / 12 + first**2 / 4) ** 2
    poly = np.array([2 * a - 7 * b + 11 * c, -b + 5 * c + 2 * d, 2 * c + 5 * d - e]) / 6
    return float(weights @ poly / weights.sum())


def _read(grid, data, probe, background=0.0, grad=False):
    field = sv.value_field(grid, data, background)
    p = wp.array(probe, wp.vec3i, device=data.device)
    a = wp.empty(len(p), wp.vec3d, device=data.device, requires_grad=grad)
    b = wp.empty_like(a)
    norms = wp.empty(len(p), wp.vec2d, device=data.device)
    wp.launch(_evaluate, len(p), [field, p], [a, b, norms], device=data.device)
    return a, b, norms


class TestWeno(unittest.TestCase):
    def test_weights_godunov_and_value_adjoint(self):
        rng = np.random.default_rng(581)
        leaves = np.array([[-1, 0, 0], [0, 0, 0]], np.int32)
        x = rng.normal(size=(16, 8, 8)).astype(np.float32)
        direction = rng.uniform(-1, 1, x.shape)
        probe = np.array([7, 3, 4])

        def reference(data, reverse):
            values = []
            for axis in np.eye(3, dtype=int):
                line = data[tuple((probe + np.arange(-3, 4)[:, None] * axis).T)]
                values.append(-_reference(line[::-1]) if reverse else _reference(line))
            return np.array(values)

        left, right = reference(x, False), reference(x, True)
        norm = [
            np.maximum.reduce([np.zeros(3), left, -right]) @ np.maximum.reduce([np.zeros(3), left, -right]),
            np.maximum.reduce([np.zeros(3), -left, right]) @ np.maximum.reduce([np.zeros(3), -left, right]),
        ]
        seeds = np.array([0.72, -0.38, 0.57])
        eps = 1e-5
        fd = seeds @ (reference(x + eps * direction, False) - reference(x - eps * direction, False)) / (2 * eps)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    grid = sv.build_blocks(wp.array(leaves, wp.vec3i, device=device), layout)
                    data = wp.array(x.ravel(), dtype=float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        a, b, norms = _read(grid, data, [[-1, 3, 4]], grad=True)
                    np.testing.assert_allclose(a.numpy()[0], left, atol=1e-12)
                    np.testing.assert_allclose(b.numpy()[0], right, atol=1e-12)
                    np.testing.assert_allclose(norms.numpy()[0], norm, atol=1e-12)
                    tape.backward(grads={a: wp.array([seeds], wp.vec3d, device=device)})
                    self.assertAlmostEqual(float(data.grad.numpy() @ direction.ravel()), fd, places=5)

    def test_signed_limits_and_extreme_samples(self):
        # The high-side stencil must read the exterior beyond int32 max, even
        # when the wrapped coordinate names an allocated leaf at the opposite end.
        leaves = [[-(1 << 28), 0, 0], [(1 << 28) - 1, 0, 0]]
        maxima = np.finfo(np.float32).max
        rng = np.random.default_rng(9)
        volume = (rng.uniform(-1, 1, (2, 8, 8, 8)) * maxima).astype(np.float32)
        line = [*volume[1, 4:8, 3, 4], -maxima, -maxima, -maxima]
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.array(leaves, wp.vec3i, device=device), "hash")
            data = wp.array(volume.ravel(), dtype=float, device=device, requires_grad=True)
            with wp.Tape() as tape:
                a, b, norms = _read(grid, data, [[2**31 - 1, 3, 4]], background=-float(maxima), grad=True)
            np.testing.assert_allclose(a.numpy()[0, 0], _reference(line), rtol=1e-12)
            np.testing.assert_allclose(b.numpy()[0, 0], -_reference(line[::-1]), rtol=1e-12)
            self.assertTrue(np.isfinite(norms.numpy()).all())
            tape.backward(grads={a: wp.array([[1, 0, 0]], wp.vec3d, device=device)})
            self.assertTrue(np.isfinite(data.grad.numpy()).all())
            self.assertEqual(np.count_nonzero(data.grad.numpy()[:512]), 0)
