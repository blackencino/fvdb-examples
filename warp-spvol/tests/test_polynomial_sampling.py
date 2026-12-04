# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import itertools
import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _sample(field: sv.ValueField, points: wp.array[wp.vec3], out: wp.array[wp.vec3]):
    i = wp.tid()
    p = points[i]
    out[i] = wp.vec3(sv.sample_nearest(field, p), sv.sample_quadratic(field, p), sv.sample_cubic(field, p))


def _evaluate(field, points):
    device = field.values.device
    if not isinstance(points, wp.array):
        points = wp.array(points, wp.vec3, device=device)
    out = wp.empty(
        len(points), wp.vec3, device=device, requires_grad=points.requires_grad or field.values.requires_grad
    )
    wp.launch(_sample, len(points), [field, points], [out], device=device)
    return out


def _basis(t, degree):
    if degree == 0:
        return np.array([1.0])
    if degree == 2:
        # Degree-two Lagrange basis at nodes (-1, 0, 1).
        return np.array([t * (t - 1) / 2, 1 - t * t, t * (t + 1) / 2])
    # Cubic Hermite basis with centered derivatives at 0 and 1.
    h00, h10 = 2 * t**3 - 3 * t * t + 1, t**3 - 2 * t * t + t
    h01, h11 = -2 * t**3 + 3 * t * t, t**3 - t * t
    return np.array([-h10 / 2, h00 - h11 / 2, h01 + h10 / 2, h11 / 2])


def _reference(values, position, degree):
    origin = np.floor(position).astype(int)
    frac = position - origin
    if degree == 0:
        return values(tuple(origin + (frac >= 0.5))), {}
    weights = [_basis(t, degree) for t in frac]
    corners = {}
    for offset in itertools.product(range(degree + 1), repeat=3):
        p = tuple(origin + offset - 1)
        corners[p] = np.prod([axis[j] for axis, j in zip(weights, offset, strict=True)])
    return sum(values(p) * w for p, w in corners.items()), corners


def _sparse_field(samples, background, layout, device, **tiles):
    grid = sv.build_from_voxels(wp.array(list(samples), wp.vec3i, device=device), layout)
    leaves = list(map(tuple, grid.leaf_coords.numpy()))
    payload = np.full((len(leaves), 8, 8, 8), np.nan, dtype=np.float32)
    for p, value in samples.items():
        payload[(leaves.index(tuple(i // 8 for i in p)), *(i % 8 for i in p))] = value
    return sv.value_field(grid, wp.array(payload.ravel(), device=device), background, **tiles)


class TestPolynomialSampling(unittest.TestCase):
    def test_full_stencil_values_and_adjoints(self):
        point = np.array([-0.25, 0.375, -0.625], dtype=np.float32)
        leaves = list(itertools.product((-1, 0), repeat=3))
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    grid = sv.build_blocks(wp.array(leaves, wp.vec3i, device=device), layout)
                    coords = grid.leaf_coords.numpy()[:, None, :] * 8 + np.indices((8, 8, 8)).reshape(3, -1).T
                    slots = {tuple(p): i for i, p in enumerate(coords.reshape(-1, 3))}
                    raw = np.random.default_rng(28).normal(size=len(slots)).astype(np.float32)

                    value = {p: float(raw[i]) for p, i in slots.items()}.__getitem__

                    values = wp.array(raw, device=device, requires_grad=True)
                    field = sv.value_field(grid, values)
                    q = wp.array([point], wp.vec3, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        out = _evaluate(field, q)
                    for j, degree in enumerate((0, 2, 3)):
                        s, weights = _reference(value, point.astype(float), degree)
                        self.assertAlmostEqual(out.numpy()[0, j], s, places=5)
                        seed = wp.array([np.eye(3)[j]], wp.vec3, device=device)
                        tape.backward(grads={out: seed})
                        expected = np.zeros(len(slots))
                        if degree == 0:
                            rounded = tuple(np.floor(point + 0.5).astype(int))
                            expected[slots[rounded]] = 1
                        else:
                            for key, weight in weights.items():
                                expected[slots[key]] += weight
                        np.testing.assert_allclose(values.grad.numpy(), expected, atol=2e-7)
                        eps = 1e-5
                        slopes = [
                            (
                                _reference(value, point + eps * e, degree)[0]
                                - _reference(value, point - eps * e, degree)[0]
                            )
                            / (2 * eps)
                            for e in np.eye(3)
                        ]
                        np.testing.assert_allclose(q.grad.numpy()[0], slopes, atol=2e-5)
                        tape.zero()

    def test_signed_background_and_poisoned_slots(self):
        samples = {(-1, 1, 2): 1.5, (0, 2, 1): 0.0}
        queries = np.array([[-0.2, 1.6, 1.75], [-0.8, 1.25, 2.125], [-5.125, 3.5, 4.0], [9.025, 0, 0]], "f4")
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                field = _sparse_field(
                    samples,
                    3.0,
                    layout,
                    device,
                    tile_signs=wp.array([-1], wp.int8, device=device),
                    tile_origin=(-1, 0, 0),
                    tile_shape=(1, 1, 1),
                )

                def value(p):
                    return samples.get(p, -3.0 if tuple(i // 8 for i in p) == (-1, 0, 0) else 3.0)

                expected = [[_reference(value, x.astype(float), order)[0] for order in (0, 2, 3)] for x in queries]
                np.testing.assert_allclose(_evaluate(field, queries).numpy(), expected, atol=1e-6)

    def test_ties_lattice_bounds_and_nonfinite(self):
        lo, large = -(2**31), 2**23 + 1
        samples = {(-1, 0, 0): 2.0, (0, 0, 0): 3.0, (1, 0, 0): 4.0, (large, 0, 0): 11.0, (lo, 0, 0): 7.0}
        queries = [
            [-0.5, 0, 0],
            [0.5, 0, 0],
            [np.nextafter(np.float32(0.5), np.float32(0)), 0, 0],
            [large, 0, 0],
            [lo, 0, 0],
            [2**31, 0, 0],
            [float("nan"), 0, 0],
            [float("-inf"), 0, 0],
            [9e20, 0, 0],
        ]
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                field = _sparse_field(samples, float("inf"), layout, device)
                out = _evaluate(field, queries).numpy()
                np.testing.assert_array_equal(out[:, 0], [3, 4, 3, 11, 7, np.inf, np.inf, np.inf, np.inf])
                np.testing.assert_array_equal(out[3:], np.tile(out[3:, 0, None], (1, 3)))

    def test_constant_position_derivatives(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_blocks(wp.array([[0, 0, 0]], wp.vec3i, device=device), layout)
                values = wp.full(512, 1e30, dtype=float, device=device, requires_grad=True)
                field = sv.value_field(grid, values, 1e30)
                q = wp.array([[0.0, 0.0, 0.0], [0.4375, 0.3125, -0.0625]], wp.vec3, device=device, requires_grad=True)
                with wp.Tape() as tape:
                    out = _evaluate(field, q)
                tape.backward(grads={out: wp.ones_like(out)})
                np.testing.assert_array_equal(out.numpy(), np.float32(1e30))
                np.testing.assert_array_equal(q.grad.numpy(), 0)

    def test_unlimited_cubic_slope(self):
        # Centred-slope cubic interpolation overshoots a flat shoulder.
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.array([[0, 0, 0]], wp.vec3i, device=device))
            values = np.broadcast_to(np.array([0, 0, 0, 1, 1, 1, 1, 1], "f4")[:, None, None], (8, 8, 8)).flatten()
            field = sv.value_field(grid, wp.array(values, device=device))
            np.testing.assert_array_equal(_evaluate(field, [[3.5, 3, 3]]).numpy(), [[1, 1.125, 1.0625]])
