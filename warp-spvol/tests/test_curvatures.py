# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import itertools
import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.func
def _components(k: sv.SurfaceCurvatures):
    return wp.vec4d(k.mean, k.gaussian, k.minimum, k.maximum)


@wp.kernel
def _measure(
    field: sv.ValueField,
    points: wp.array[wp.vec3i],
    gradients: wp.array[wp.vec3d],
    hessians: wp.array[wp.mat33d],
    curvatures: wp.array[wp.vec4d],
):
    i = wp.tid()
    g, h = sv.field_derivatives(field, points[i])
    gradients[i] = g
    hessians[i] = h
    curvatures[i] = _components(sv.surface_curvatures(g, h))


@wp.kernel
def _curvatures(
    gradients: wp.array[wp.vec3d],
    hessians: wp.array[wp.mat33d],
    threshold: wp.float64,
    out: wp.array[wp.vec4d],
):
    i = wp.tid()
    out[i] = _components(sv.surface_curvatures(gradients[i], hessians[i], threshold))


def _evaluate(field, points):
    device = field.values.device
    p = wp.array(points, wp.vec3i, device=device)
    outputs = [
        wp.empty(len(p), dtype, device=device, requires_grad=field.values.requires_grad)
        for dtype in (wp.vec3d, wp.mat33d, wp.vec4d)
    ]
    wp.launch(_measure, len(p), [field, p], outputs, device=device)
    return outputs


def _reference(g, h):
    # The last two right singular vectors span the level set tangent plane.
    if np.linalg.norm(g) == 0:
        return np.zeros(4)
    tangents = np.linalg.svd(g[None, :])[2][1:]
    a, b = np.linalg.eigvalsh(tangents @ h @ tangents.T / np.linalg.norm(g))
    return np.array([(a + b) / 2, a * b, a, b])


class TestCurvatures(unittest.TestCase):
    def test_quadratic_and_curvature_flow(self):
        leaves = np.array(list(itertools.product((-1, 0), repeat=3)), dtype=np.int32)
        local = np.indices((8,) * 3).reshape(3, -1).T
        sites = (leaves[:, None, :] * 8 + local).reshape(-1, 3)
        hessian = np.array([[4, 1, -2], [1, 6, 3], [-2, 3, -8]], float)
        linear = np.array([3, -2, 2], float)
        values = (sites @ linear + 0.5 * np.sum((sites @ hessian) * sites, axis=1)).astype("f")
        points = sites[np.max(abs(sites), axis=1) <= 2]
        grad = points @ hessian + linear
        expected = [_reference(g, hessian) for g in grad]
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_blocks(wp.array(leaves, wp.vec3i, device=device), layout)
                field = sv.value_field(grid, wp.array(values, device=device))
                g, h, k = _evaluate(field, points)
                np.testing.assert_array_equal(g.numpy(), grad)
                np.testing.assert_array_equal(h.numpy(), np.broadcast_to(hessian, (len(points), 3, 3)))
                np.testing.assert_allclose(k.numpy(), expected, rtol=2e-12, atol=2e-13)
                updated = sv.mean_curvature_flow(field, 0.125, preserve_volume=False)
                in_box = np.max(abs(sites), axis=1) <= 2
                np.testing.assert_allclose(
                    (updated.values.numpy() - values)[in_box],
                    0.25 * np.linalg.norm(grad, axis=1) * k.numpy()[:, 0],
                    atol=4e-6,
                    rtol=1e-5,
                )

    def test_hessian_cancellation_with_distant_exponents(self):
        largest = np.finfo(np.float32).max
        data = np.zeros((8, 8, 8), dtype=np.float32)
        data[3, 3, 3] = largest / 2
        data[2, 3, 3] = 1
        data[4, 3, 3] = largest
        data[4, 4, 3] = data[4, 2, 3] = largest
        data[2, 2, 3] = 1
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device))
            field = sv.value_field(grid, wp.array(data.ravel(), device=device))
            h = _evaluate(field, [[3, 3, 3]])[1].numpy()[0]
            self.assertEqual(h[0, 0], 1)
            self.assertEqual(h[0, 1], 0.25)
            self.assertEqual(h[1, 0], 0.25)

    def test_sphere_sdf_converges_in_physical_units(self):
        # A unit-radius sphere sampled on successively finer lattices. Centered
        # tangential seconds of the Euclidean distance are only second-order exact.
        local = np.indices((8, 8, 8)).reshape(3, -1).T
        radii = np.array([4, 8, 16, 32])
        origin = np.array([3, 3, 3])
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device))
            measured = []
            for radius in radii:
                offsets = local - origin + np.array([radius, 0, 0])
                phi = (np.linalg.norm(offsets, axis=1) - radius).astype("f")
                field = sv.value_field(grid, wp.array(phi, device=device))
                k = _evaluate(field, [origin])[2].numpy()[0]
                # Curvatures computed on a unit voxel lattice are in inverse
                # voxels or inverse squared voxels, respectively.
                measured.append(k * [radius, radius**2, radius, radius])
            error = np.abs(np.array(measured) - 1.0)
            self.assertTrue(np.all(error[1:] < 0.27 * error[:-1]))
            self.assertLess(float(error[-1].max()), 5.0e-4)

    def test_analytic_surfaces_and_singular_adjoint(self):
        # sphere, cylinder, saddle, plane, no normal, near-zero normal, opposite
        # orientation, and a spectrum with principal curvatures 48 decades apart.
        g = np.array(
            [[0, 0, 6], [0, 0, 6], [0, 0, 1], [1, 2, 3], [0, 0, 0], [0, 0, 1e-10], [0, 0, -6], [0, 0, 1]], float
        )
        h = np.stack(
            [
                np.diag(x)
                for x in (
                    [2, 2, 2],
                    [2, 0, 2],
                    [2, -2, 0],
                    [0, 0, 0],
                    [1, 1, 0],
                    [1, 1, 0],
                    [-2, -2, -2],
                    [1e24, 1e-24, 0],
                )
            ]
        )
        expected = [
            [1 / 3, 1 / 9, 1 / 3, 1 / 3],
            [1 / 6, 0, 0, 1 / 3],
            [0, -4, -2, 2],
            [0] * 4,
            [0] * 4,
            [0] * 4,
            [-1 / 3, 1 / 9, -1 / 3, -1 / 3],
            [5e23, 1, 1e-24, 1e24],
        ]
        for device in wp.get_devices():
            grads = wp.array(g, wp.vec3d, device=device, requires_grad=True)
            hessians = wp.array(h, wp.mat33d, device=device, requires_grad=True)
            curves = wp.empty(len(g), wp.vec4d, device=device, requires_grad=True)
            with wp.Tape() as tape:
                wp.launch(_curvatures, len(g), [grads, hessians, 1e-9], [curves], device=device)
            np.testing.assert_allclose(curves.numpy(), expected, rtol=1e-12, atol=0)
            seed = np.zeros((len(g), 4))
            seed[[0, 4, 5], 3] = 1
            tape.backward(grads={curves: wp.array(seed, wp.vec4d, device=device)})
            np.testing.assert_array_equal(hessians.grad.numpy()[4:6], 0)
            np.testing.assert_array_equal(grads.grad.numpy()[4:6], 0)
            np.testing.assert_allclose(hessians.grad.numpy()[0], np.diag([1 / 12, 1 / 12, 0]), atol=1e-15)

    def test_rotated_umbilic_and_almost_singular_tangent(self):
        normal = np.array([1.0, 2.0, 3.0])
        length = np.linalg.norm(normal)
        expected_grad = (np.eye(3) - np.outer(normal, normal) / length**2) / (2 * length)
        b = 2**27 + 1
        gradients = [normal, [0, 0, 1], [0, 0, 1e-220], [0, 0, 1e220]]
        hessians = [np.eye(3), [[b + 1, b, 0], [b, b - 1, 0], [0, 0, 0]], 1e-220 * np.eye(3), 1e220 * np.eye(3)]
        for device in wp.get_devices():
            g = wp.array(gradients, wp.vec3d, device=device)
            h = wp.array(hessians, wp.mat33d, device=device, requires_grad=True)
            k = wp.empty(len(g), wp.vec4d, device=device, requires_grad=True)
            with wp.Tape() as tape:
                wp.launch(_curvatures, len(g), [g, h, 0.0], [k], device=device)
            seed = np.zeros((len(g), 4))
            seed[0, 2] = 1
            tape.backward(grads={k: wp.array(seed, wp.vec4d, device=device)})
            np.testing.assert_allclose(h.grad.numpy()[0], expected_grad, atol=1e-15)
            np.testing.assert_allclose(k.numpy()[0], [1 / length, 1 / length**2, 1 / length, 1 / length], rtol=1e-14)
            np.testing.assert_allclose(k.numpy()[1], [b, -1, -0.5 / b, 2 * b], rtol=1e-14, atol=0)
            np.testing.assert_allclose(k.numpy()[2:], 1.0, rtol=1e-15)

    def test_masked_derivative_loss_and_boundary(self):
        # Poisoned inactive slots, a signed inner tile, and diagonals whose
        # second coordinate crosses the int32 lattice boundary.
        lo, hi = -(2**31), 2**31 - 1
        points = np.array([[-1, 0, 0], [0, -1, 0], [lo, lo, 0], [hi, hi, 0]], dtype=np.int64)
        offsets = np.array([d for d in itertools.product((-1, 0, 1), repeat=3) if np.count_nonzero(d) <= 2])
        sites = np.unique((points[:, None] + offsets).reshape(-1, 3), axis=0)
        sites = sites[(np.min(sites, axis=1) >= lo) & (np.max(sites, axis=1) <= hi)]
        sites = sites[np.arange(len(sites)) % 4 != 0]
        rng = np.random.default_rng(464)
        value = rng.integers(-50, 50, len(sites)).astype(float) / 8
        direction = rng.choice([-1.0, 1.0], len(sites))
        axes = np.eye(3, dtype=np.int64)
        seed = rng.standard_normal((len(points), 4))

        def reference(data):
            lut = dict(zip(map(tuple, sites), data, strict=True))

            def read(p):
                return lut.get(tuple(p), -4.0 if tuple(p // 8) == (-1, 0, 0) else 4.0)

            vectors = []
            matrices = []
            for p in points:
                minus = np.array([read(p - d) for d in axes])
                plus = np.array([read(p + d) for d in axes])
                h = np.diag(plus + minus - 2 * read(p))
                for i, j in itertools.combinations(range(3), 2):
                    a, b = axes[[i, j]]
                    h[i, j] = h[j, i] = (read(p + a + b) + read(p - a - b) - read(p + a - b) - read(p - a + b)) / 4
                vectors.append((plus - minus) / 2)
                matrices.append(h)
            return (
                np.array(vectors),
                np.array(matrices),
                np.stack([_reference(g, h) for g, h in zip(vectors, matrices, strict=True)]),
            )

        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_from_voxels(wp.array(sites, wp.vec3i, device=device), layout)
                keys = {tuple(c): i for i, c in enumerate(grid.leaf_coords.numpy())}
                slots = np.array(
                    [512 * keys[tuple(p // 8)] + (p[0] % 8) * 64 + (p[1] % 8) * 8 + p[2] % 8 for p in sites]
                )
                data = np.full(len(keys) * 512, np.nan, np.float32)
                data[slots] = value
                field = sv.value_field(
                    grid,
                    wp.array(data, device=device, requires_grad=True),
                    4,
                    tile_origin=(-1, 0, 0),
                    tile_shape=(1, 1, 1),
                    tile_signs=wp.array([-1], wp.int8, device=device),
                )
                with wp.Tape() as tape:
                    g, h, k = _evaluate(field, points)
                expected = reference(value)
                for array, target in zip((g, h, k), expected, strict=True):
                    np.testing.assert_allclose(array.numpy(), target, rtol=2e-12, atol=2e-13)
                tape.backward(grads={k: wp.array(seed, wp.vec4d, device=device)})
                hstep = 2.0**-12
                plus = reference(value + direction * hstep)[2]
                minus = reference(value - direction * hstep)[2]
                np.testing.assert_allclose(
                    field.values.grad.numpy()[slots] @ direction,
                    np.sum(seed * (plus - minus)) / (2 * hstep),
                    atol=2e-5,
                    rtol=2e-6,
                )
