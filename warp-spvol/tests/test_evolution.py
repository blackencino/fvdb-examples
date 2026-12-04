# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import itertools
import unittest

import numpy as np
import warp as wp

from warp_spvol import advect, mean_curvature_flow, rebuild_band, reinitialize_sdf
from warp_spvol._src.field import value_field
from warp_spvol._src.grid import build_blocks


def _pack(a):
    """Convert an (8m, 8n, 8p) array to lexicographic leaf storage."""
    m, n, p = (s // 8 for s in a.shape)
    return a.reshape(m, 8, n, 8, p, 8).transpose(0, 2, 4, 1, 3, 5).flatten()


def _grid(shape, layout, device):
    leaves = list(itertools.product(*(range(i // 8) for i in shape)))
    return build_blocks(wp.array(leaves, dtype=wp.vec3i, device=device), layout)


def _mcf_step(a, dt, width, preserve):
    """Independent float64 tensor-form projection of the Cartesian Hessian."""
    background = np.pad(a.astype(np.float64), 1, constant_values=width)

    def offset(d):
        return background[tuple(slice(1 + i, 1 + i + n) for i, n in zip(d, a.shape, strict=True))]

    axes = np.eye(3, dtype=int)
    grad = np.stack([(offset(e) - offset(-e)) / 2 for e in axes], axis=-1)
    hess = np.empty((*a.shape, 3, 3), dtype=np.float64)
    for i, u in enumerate(axes):
        for j, v in enumerate(axes):
            if i == j:
                hess[..., i, j] = offset(u) + offset(-u) - 2 * a
            else:
                hess[..., i, j] = (offset(u + v) + offset(-u - v) - offset(u - v) - offset(v - u)) / 4
    g2 = np.maximum(np.einsum("...i,...i->...", grad, grad), 1e-8)
    k = (np.trace(hess, axis1=-2, axis2=-1) - np.einsum("...i,...ij,...j->...", grad, hess, grad) / g2) / np.sqrt(g2)
    rate = np.sqrt(g2) * np.clip(width - np.abs(a), 0, 1)
    delta = np.where(np.abs(a) < 1.5, (1 + np.cos(np.pi * a / 1.5)) / 3, 0)
    mean = np.sum(k * rate * delta) / np.sum(rate * delta) if preserve else 0.0
    return a + dt * rate * (k - mean), delta


class TestEvolution(unittest.TestCase):
    def test_curvature_and_constrained_volume(self):
        p = np.stack(np.indices((16,) * 3), axis=-1)
        a = np.clip((np.linalg.norm((p - [6.9, 7.15, 7.3]) / [4.8, 3.6, 2.9], axis=-1) - 1) * 3.6, -3, 3)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=str(device), layout=layout):
                    grid = _grid(a.shape, layout, device)
                    field = value_field(grid, wp.array(_pack(a).astype(np.float32), device=device), 3)
                    for preserve in (False, True):
                        ref, delta = _mcf_step(a, 0.1, 3, preserve)
                        out = mean_curvature_flow(field, 0.1, half_width=3, preserve_volume=preserve)
                        values = out.values.numpy()
                        np.testing.assert_allclose(values, _pack(ref), rtol=2e-5, atol=1.5e-6)
                        dv = np.dot(_pack(delta), values - field.values.numpy())
                        if preserve:
                            self.assertLess(abs(dv), 2e-5)
                        else:
                            self.assertGreater(dv, 4)

    def test_curvature_tape_through_global_constraint(self):
        p = np.stack(np.indices((8,) * 3), axis=-1)
        a = np.clip(np.linalg.norm((p - [3.1, 3.6, 3.27]) / [1, 1.2, 0.8], axis=-1) - 2.2, -3, 3).astype(np.float32)
        seed = np.zeros(512, np.float32)
        seed[np.ravel_multi_index((1, 3, 3), a.shape)] = 1
        # A distant shape perturbation affects this output only via the integrated mean.
        direction = np.zeros_like(a)
        direction[5:, 2:6, 2:6] = 1
        for device in wp.get_devices():
            grid = _grid(a.shape, "hash", device)

            def evolve(array, grad, grid=grid):
                field = value_field(
                    grid, wp.array(array.flatten(), device=grid.leaf_coords.device, requires_grad=grad), 3
                )
                return field, mean_curvature_flow(field, 0.11, steps=2, half_width=3)

            with wp.Tape() as tape:
                field, out = evolve(a, True)
            tape.backward(grads={out.values: wp.array(seed, device=device)})
            predicted = np.dot(field.values.grad.numpy(), direction.ravel())
            h = 0.004
            plus = np.dot(evolve(a + h * direction, False)[1].values.numpy(), seed)
            minus = np.dot(evolve(a - h * direction, False)[1].values.numpy(), seed)
            numerical = (plus - minus) / (2 * h)
            self.assertGreater(abs(numerical), 7e-4)
            np.testing.assert_allclose(predicted, numerical, rtol=0.02, atol=3e-5)

    def test_advection_affine_and_velocity_gradient(self):
        x, y, z = np.indices((16, 8, 8), dtype=np.float32)
        a = 2 * x + 3 * y - 0.5 * z
        p = (8, 4, 4)
        seed = np.zeros(a.shape, np.float32)
        seed[p] = 1
        for device in wp.get_devices():
            for layout, method in itertools.product(("tree", "hash"), ("linear", "monotone_cubic")):
                with self.subTest(layout=layout, method=method, device=str(device)):
                    grid = _grid(a.shape, layout, device)
                    field = value_field(grid, wp.array(_pack(a), device=device, requires_grad=True), 50)
                    vel = wp.array([[0.21, -0.37, 0.4]], dtype=wp.vec3, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        out = advect(field, vel, 0.5, interpolation=method)
                    tape.backward(grads={out: wp.array(_pack(seed), device=device)})
                    np.testing.assert_allclose(
                        out.numpy().dot(_pack(seed)), a[p] - 0.5 * (2 * 0.21 - 3 * 0.37 - 0.5 * 0.4), atol=3e-6
                    )
                    np.testing.assert_allclose(vel.grad.numpy()[0], [-1, -1.5, 0.25], atol=1e-5)
                    self.assertAlmostEqual(field.values.grad.numpy().sum(), 1, places=5)

    def test_transport_preserves_large_integer_origins(self):
        ramp = np.indices((8, 8, 8), dtype=np.float32)[0]
        for device in wp.get_devices():
            for leaf_x in (2**25, -(2**25), 268435455):
                grid = build_blocks(wp.array([[leaf_x, 0, 0]], dtype=wp.vec3i, device=device), "hash")
                for method in ("linear", "monotone_cubic"):
                    with self.subTest(device=device, leaf_x=leaf_x, method=method):
                        field = value_field(grid, wp.array(ramp.ravel(), device=device), 12)
                        zero = wp.zeros(1, wp.vec3, device=device)
                        np.testing.assert_array_equal(
                            advect(field, zero, 1, interpolation=method).numpy(), ramp.ravel()
                        )
                        velocity = wp.array([[0.25, 0, 0]], dtype=wp.vec3, device=device, requires_grad=True)
                        with wp.Tape() as tape:
                            out = advect(field, velocity, 1, interpolation=method)
                        seed = np.zeros_like(ramp)
                        seed[4, 4, 4] = 1
                        tape.backward(grads={out: wp.array(seed.ravel(), device=device)})
                        self.assertAlmostEqual(out.numpy().reshape(ramp.shape)[4, 4, 4], 3.75)
                        self.assertAlmostEqual(velocity.grad.numpy()[0, 0], -1)

    def test_rebuilt_band_adjoint_tracks_an_interpolated_crossing(self):
        # On a planar interface, distance at x=6 is 2 + a/(b-a),
        # where a and b are the input samples at x=4 and 5.
        x = np.indices((8, 8, 8), dtype=np.float32)[0]
        phi = x - 4.25
        for device in wp.get_devices():
            grid = _grid(x.shape, "hash", device)
            field = value_field(grid, wp.array(phi.ravel(), device=device, requires_grad=True), 4)
            with wp.Tape() as tape:
                out = rebuild_band(field, 3, iterations=4)
            leaves = out.grid.leaf_coords.numpy()
            leaf = int(np.flatnonzero(np.all(leaves == 0, axis=1))[0])
            seed = np.zeros(len(out.values), dtype=np.float32)
            site = leaf * 512 + 6 * 64 + 4 * 8 + 4
            seed[site] = 1
            tape.backward(grads={out.values: wp.array(seed, device=device)})
            self.assertAlmostEqual(out.values.numpy()[site], 1.75)
            reference = np.zeros_like(phi)
            reference[4:6, 4, 4] = [0.75, 0.25]
            np.testing.assert_allclose(field.values.grad.numpy().reshape(x.shape), reference, atol=1e-6)

    def test_reinitialization_adjoint_with_equal_upwind_distances(self):
        center = np.array([3, 3, 3])
        for device in wp.get_devices():
            grid = _grid((8, 8, 8), "hash", device)
            for axes in (2, 3):
                with self.subTest(device=device, axes=axes):
                    phi = np.full((8,) * 3, 4.0, np.float32)
                    reference = np.zeros_like(phi)
                    for axis in np.eye(3, dtype=int)[:axes]:
                        near, far = tuple(center - axis), tuple(center - 2 * axis)
                        phi[near], phi[far] = 1, -1
                        # Each half-voxel intercept has derivative 1/4 at either
                        # endpoint. The Eikonal root weights each equal axis by 1/n.
                        reference[near] = reference[far] = 0.25 / axes
                    values = wp.array(phi.ravel(), device=device, requires_grad=True)
                    field = value_field(grid, values, 4)
                    with wp.Tape() as tape:
                        out = reinitialize_sdf(field, 4, iterations=1)
                    seed = np.zeros_like(phi)
                    seed[tuple(center)] = 1
                    tape.backward(grads={out.values: wp.array(seed.ravel(), device=device)})
                    expected = 0.5 + 1 / np.sqrt(axes)
                    self.assertAlmostEqual(out.values.numpy().reshape(phi.shape)[tuple(center)], expected, places=6)
                    np.testing.assert_allclose(values.grad.numpy().reshape(phi.shape), reference, atol=2e-7)

    def test_reinitialization_interface_seeds_are_scale_invariant(self):
        # The same zero plane lies midway between x=3 and x=4 at every field scale.
        x = np.indices((8, 8, 8), dtype=np.float32)[0]
        for device in wp.get_devices():
            grid = _grid(x.shape, "hash", device)
            for scale in (1e20, 1e-25):
                with self.subTest(device=device, scale=scale):
                    phi = np.where(x < 4, -scale, scale).astype(np.float32)
                    field = value_field(grid, wp.array(phi.ravel(), device=device), 2)
                    out = reinitialize_sdf(field, 2, iterations=0)
                    np.testing.assert_allclose(out.values.numpy().reshape(x.shape)[3:5, 4, 4], [-0.5, 0.5])

    def test_reinitialization_of_rescaled_plane_and_reband(self):
        # Extra slab at x=40 is saturated exterior; all six faces of the primary
        # slab stay away from the chosen samples except the x=-1 signed tile.
        x = np.indices((8,) * 3, dtype=np.float32)[0]
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(layout=layout, device=str(device)):
                    leaves = [(0, 0, 0)] + [
                        (0, y, z) for y, z in itertools.product(range(-1, 2), repeat=2) if (y, z) != (0, 0)
                    ]
                    coords = wp.array([*leaves, (5, 0, 0)], dtype=wp.vec3i, device=device)
                    grid = build_blocks(coords, layout)
                    for zero in (4.25, 4.0):
                        a = np.concatenate([np.tile((1.7 * (x - zero)).ravel(), 9), np.full(512, 7, np.float32)])
                        field = value_field(
                            grid,
                            wp.array(a, device=device),
                            7,
                            tile_signs=wp.full(9, -1, dtype=wp.int8, device=device),
                            tile_shape=(1, 3, 3),
                            tile_origin=(-1, -1, -1),
                        )
                        clipped = reinitialize_sdf(field, 2)
                        ref = np.clip(x[:, 4, 4] - zero, -2, 2)
                        np.testing.assert_allclose(
                            clipped.values.numpy()[:512].reshape(x.shape)[:, 4, 4], ref, atol=1e-6
                        )
                        rebuilt = rebuild_band(field, 2)
                        leaves = list(map(tuple, rebuilt.grid.leaf_coords.numpy()))
                        self.assertIn((-1, 0, 0), leaves)
                        self.assertNotIn((5, 0, 0), leaves)
                        v = rebuilt.values.numpy().reshape(-1, 8, 8, 8)
                        np.testing.assert_allclose(v[leaves.index((0, 0, 0)), :, 4, 4], ref, atol=1e-6)
                        self.assertTrue(np.all(v[leaves.index((-1, 0, 0))] < 0))
                        self.assertEqual(rebuilt.background, 2)

    def test_cubic_limiter_and_out_of_domain_backtrace(self):
        x = np.indices((8,) * 3, dtype=np.float32)[0]
        t = 0.25
        m0, m1 = 2 * 5 * 7 / 12, 2 * 7 * 9 / 16
        expected = (
            (2 * t**3 - 3 * t**2 + 1) * 9
            + (t**3 - 2 * t**2 + t) * m0
            + (-2 * t**3 + 3 * t**2) * 16
            + (t**3 - t**2) * m1
        )
        for device in wp.get_devices():
            grid = _grid(x.shape, "hash", device)
            field = value_field(grid, wp.array(x.ravel() ** 2, device=device), 2.5)
            v = wp.array([[-0.25, 0, 0]], dtype=wp.vec3, device=device)
            result = advect(field, v, 1, interpolation="monotone_cubic")
            self.assertAlmostEqual(result.numpy().reshape(x.shape)[3, 3, 3], expected, places=5)
            far = wp.array([[-(2**31), 0, 0]], dtype=wp.vec3, device=device)
            np.testing.assert_array_equal(advect(field, far, 1, interpolation="monotone_cubic").numpy(), 2.5)

    def test_monotone_transport_affine_value_and_adjoints_across_scales(self):
        x, y, z = np.indices((8, 8, 8))
        coord = (3, 3, 5)
        cotangent = np.zeros(x.shape, dtype=np.float32)
        cotangent[coord] = 1.0
        velocity = np.array([0.75, -0.125, 0.5])
        p = np.asarray(coord) - velocity
        normal = np.array([1.0, 2.0, -0.5])

        # On a straight line the harmonic mean assigns half its derivative
        # to each input slope. The resulting four coefficients are separable.
        def weights(u):
            h10 = u * (1 - u) ** 2
            h01 = u * u * (3 - 2 * u)
            h11 = u * u * (u - 1)
            return np.array([-0.5 * h10, 1 - h01 - 0.5 * h11, h01 + 0.5 * h10, 0.5 * h11])

        wx, wy, wz = (weights(t) for t in p % 1)
        expected = np.zeros(x.shape)
        expected[1:5, 2:6, 3:7] = np.einsum("i,j,k->ijk", wx, wy, wz)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = _grid(x.shape, layout, device)
                for exponent in (-100, 0, 64, 120):
                    with self.subTest(device=device, layout=layout, exponent=exponent):
                        scale = 2.0**exponent
                        values = wp.array(
                            ((x + 2 * y - 0.5 * z) * scale).ravel(), float, device=device, requires_grad=True
                        )
                        v = wp.array([velocity], wp.vec3, device=device, requires_grad=True)
                        with wp.Tape() as tape:
                            out = advect(value_field(grid, values), v, 1, interpolation="monotone_cubic")
                        self.assertEqual(out.numpy().reshape(x.shape)[coord], scale * (p @ normal))
                        tape.backward(grads={out: wp.array(cotangent.ravel(), float, device=device)})
                        np.testing.assert_allclose(v.grad.numpy()[0], -scale * normal, atol=0, rtol=1e-6)
                        np.testing.assert_allclose(values.grad.numpy().reshape(x.shape), expected, atol=1e-8)

    def test_monotone_transport_near_right_endpoint(self):
        # Constant levels on the two sides of the leaf seam give zero slopes
        # there. The interpolant is a smoothstep in the distance to the seam.
        high = 2.0**100
        leaf_coords = [[-1, 0, 0], [0, 0, 0]]
        sites = [7 * 64 + 3 * 8 + 4, 512 + 3 * 8 + 4]
        seed = np.zeros(1024, dtype=np.float32)
        seed[sites[1]] = 1
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = build_blocks(wp.array(leaf_coords, wp.vec3i, device=device), layout)
                for eps in (2.0**-27, 2.0**-60):
                    with self.subTest(device=device, layout=layout, eps=eps):
                        values = wp.array(np.repeat([high, 1], 512), float, device=device, requires_grad=True)
                        velocity = wp.array([[eps, 0, 0]], wp.vec3, device=device, requires_grad=True)
                        with wp.Tape() as tape:
                            out = advect(value_field(grid, values), velocity, 1, interpolation="monotone_cubic")
                        weight = eps**2 * (3 - 2 * eps)
                        self.assertEqual(out.numpy()[sites[1]], np.float32(1 + (high - 1) * weight))
                        tape.backward(grads={out: wp.array(seed, float, device=device)})
                        derivative = (high - 1) * 6 * eps * (1 - eps)
                        np.testing.assert_allclose(velocity.grad.numpy(), [[derivative, 0, 0]], atol=0, rtol=1e-6)
                        np.testing.assert_allclose(values.grad.numpy()[sites], [weight, 1 - weight], atol=0, rtol=1e-6)

    def test_rebuild_finds_interfaces_between_inactive_signed_tiles(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    empty = build_blocks(wp.empty(0, wp.vec3i, device=device), layout)
                    # A closed negative cube from x=-8 through 7, y,z=0 through 15.
                    field = value_field(
                        empty,
                        wp.empty(0, float, device=device),
                        4,
                        tile_signs=wp.full(8, -1, wp.int8, device=device),
                        tile_origin=(-1, 0, 0),
                        tile_shape=(2, 2, 2),
                    )
                    band = rebuild_band(field, 3)
                    blocks = {tuple(p): leaf for leaf, p in enumerate(band.grid.leaf_coords.numpy())}
                    self.assertIn((-1, 0, 0), blocks)
                    self.assertIn((-2, 0, 0), blocks)
                    values = band.values.numpy().reshape(-1, 8, 8, 8)
                    # Well away from the other faces the distance is to the plane x=-8.5.
                    for x in range(-12, -4):
                        observed = values[blocks[x // 8, 0, 0], x % 8, 6, 6]
                        self.assertAlmostEqual(observed, np.clip(-8.5 - x, -3, 3), places=5)

    def test_linear_transport_with_infinite_exterior(self):
        for device in wp.get_devices():
            grid = _grid((8, 8, 8), "tree", device)
            values = wp.full(512, 3.0, dtype=float, device=device)
            field = value_field(grid, values, float("inf"))
            still = wp.zeros(1, wp.vec3, device=device)
            np.testing.assert_array_equal(advect(field, still, 1.0).numpy(), 3.0)
