# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol.examples import taubin_smoothing


class TestSubcellRedistance(unittest.TestCase):
    def test_example_imports(self):
        for name in ("laplacian_smooth", "redistance", "subcell_redistance", "taubin_smooth"):
            self.assertIs(getattr(taubin_smoothing, name), getattr(sv, name))

    def test_alternating_scalar_and_channel_launches(self):
        # Warp 1.20 can specialize a generic device read to the first array
        # rank it sees. Exercise both launch orders with distinct channel data.
        for device in wp.get_devices():
            grid = sv.build_from_voxels(wp.array([[0, 0, 0], [1, 0, 0]], wp.vec3i, device=device))
            for dtype, ranks in ((wp.float32, (1, 2, 1)), (wp.float64, (2, 1, 2))):
                for ndim in ranks:
                    values = np.array([[6, 18, 30], [12, 24, 36]], dtype=np.float64)
                    if ndim == 1:
                        values = values[:, 0].copy()
                    samples = wp.array(values, dtype=dtype, device=device, requires_grad=True)
                    seeds = np.arange(1, 1 + samples.size).reshape(samples.shape)
                    with wp.Tape() as tape:
                        result = sv.laplacian_smooth(grid, samples, boundary_value=0)
                    tape.backward(grads={result: wp.array(seeds, dtype=dtype, device=device)})
                    np.testing.assert_allclose(result.numpy(), values[::-1] / 6)
                    np.testing.assert_allclose(samples.grad.numpy(), seeds[::-1] / 6)

    def test_parameter_precision(self):
        tiny = float(np.finfo(np.float32).smallest_subnormal)
        for device in wp.get_devices():
            for n in (0, 1):
                grid = sv.build_from_voxels(wp.zeros(n, wp.vec3i, device=device))
                single = wp.zeros(n, wp.float32, device=device)
                double = wp.zeros(n, wp.float64, device=device)
                for value in (1e-50, 1e100):
                    with self.assertRaisesRegex(ValueError, "half_width"):
                        sv.taubin_smooth(grid, single, value)
                    with self.assertRaisesRegex(ValueError, "half_width"):
                        sv.redistance(grid, single, value, iterations=1)
                    with self.assertRaisesRegex(ValueError, "voxel_size"):
                        sv.redistance(grid, single, 1, voxel_size=value, iterations=1)
                    with self.assertRaisesRegex(ValueError, "voxel_size"):
                        sv.subcell_redistance(grid, single, voxel_size=value, iterations=1)
                    np.testing.assert_allclose(sv.laplacian_smooth(grid, double, boundary_value=value).numpy(), value)
                    np.testing.assert_array_equal(
                        sv.redistance(grid, double, value, voxel_size=value, iterations=1).numpy(), 0
                    )
                    np.testing.assert_array_equal(
                        sv.subcell_redistance(grid, double, voxel_size=value, iterations=1).numpy(), 0
                    )
                with self.assertRaisesRegex(ValueError, "boundary_value"):
                    sv.laplacian_smooth(grid, single, boundary_value=1e100)
                for dtype_samples, h in ((single, 1.25e38), (double, 1e308)):
                    with self.assertRaisesRegex(ValueError, r"band \* voxel_size"):
                        sv.subcell_redistance(grid, dtype_samples, band=3, voxel_size=h, iterations=1)
                np.testing.assert_array_equal(sv.laplacian_smooth(grid, single, boundary_value=1e-50).numpy(), 0)
                np.testing.assert_array_equal(sv.laplacian_smooth(grid, single, boundary_value=tiny).numpy(), tiny)
                np.testing.assert_array_equal(
                    sv.redistance(grid, single, tiny, voxel_size=tiny, iterations=1).numpy(), 0
                )
                np.testing.assert_array_equal(
                    sv.subcell_redistance(grid, single, voxel_size=tiny, iterations=1).numpy(), 0
                )
                # A wide integer band can still denote a finite physical width.
                np.testing.assert_array_equal(
                    sv.subcell_redistance(grid, double, band=10**310, voxel_size=1e-310, iterations=1).numpy(), 0
                )
                # On opposite sides of the float32 overflow midpoint both
                # products round to the same float64 before a naive second cast.
                count = 2**277 - 2**252
                np.testing.assert_array_equal(
                    sv.subcell_redistance(grid, single, band=count - 1, voxel_size=tiny, iterations=1).numpy(), 0
                )
                with self.assertRaisesRegex(ValueError, r"band \* voxel_size"):
                    sv.subcell_redistance(grid, single, band=count, voxel_size=tiny, iterations=1)

    def test_anchor_uses_second_ring(self):
        # The +1 neighbor has a steep outgoing face. Its slope of 9 changes
        # the -1 sample's anchor and gives the +1 row a measurable gradient.
        for device in wp.get_devices():
            grid = sv.build_from_voxels(wp.array([[-1, 0, 0], [0, 0, 0], [1, 0, 0]], wp.vec3i, device=device))
            x = sv.active_voxels(grid).numpy()[:, 0]
            values = np.choose(x + 1, [-4.0, 1.0, 10.0])
            source = wp.array(values, wp.float64, device=device, requires_grad=True)
            seed = (x == -1).astype(float)
            with wp.Tape() as tape:
                output = sv.subcell_redistance(grid, source, band=12, iterations=1)
            tape.backward(grads={output: wp.array(seed, wp.float64, device=device)})
            self.assertAlmostEqual(float(output.numpy()[x == -1][0]), -2.4 - 1.6 / 9)
            self.assertAlmostEqual(float(source.grad.numpy()[x == 1][0]), 1.6 / 81)

    def test_two_site_anchor_and_adjoint(self):
        # D/h = phi / (b-a) on an isolated crossing. Both signed anchors
        # depend on both samples even when the neighbor table crosses a leaf.
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_from_voxels(wp.array([[-9, 1, 0], [-8, 1, 0]], wp.vec3i, device=device), layout)
                x = sv.active_voxels(grid).numpy()[:, 0]
                values = np.where(x == -9, -0.2, 0.6)
                seed = np.where(x == -9, 1.3, -0.7)
                field = wp.array(values, wp.float64, device=device, requires_grad=True)
                for order, blend in ((1, 0.4), (2, 0.32), (3, 1 - (1 - 0.4 + 0.4**2 / 2 - 0.4**3 / 6))):
                    with wp.Tape() as tape:
                        output = sv.subcell_redistance(grid, field, iterations=1, order=order)
                    tape.backward(grads={output: wp.array(seed, wp.float64, device=device)})
                    np.testing.assert_allclose(output.numpy(), values + blend * (values / 0.8 - values), atol=1e-14)
                    grad_d = np.where(x == -9, 0.6, 0.2) / 0.8**2
                    np.testing.assert_allclose(field.grad.numpy(), (1 - blend) * seed + blend * seed.sum() * grad_d)
                    tape.zero()
                quantum = np.nextafter(0.0, 1.0)
                tiny = np.where(x == -9, -quantum, quantum)
                result = sv.subcell_redistance(grid, wp.array(tiny, wp.float64, device=device), iterations=1)
                np.testing.assert_array_equal(result.numpy(), 400001 * tiny)
                largest = np.finfo(np.float64).max
                wide = np.where(x == -9, -0.5, 0.5) * largest
                result = sv.subcell_redistance(
                    grid, wp.array(wide, wp.float64, device=device), voxel_size=largest * 0.25, iterations=1
                )
                np.testing.assert_allclose(result.numpy() / largest, np.where(x == -9, -0.35, 0.35))

    def test_oblique_plane_uses_euclidean_anchor(self):
        for device in wp.get_devices():
            grid = sv.build_box((-4, -4, -4), (4, 4, 4), device=device)
            points = sv.active_voxels(grid).numpy()
            h = 0.25
            exact = h * (points @ [1, 2, 3] - 0.375) / np.sqrt(14)
            # Every selected point has a crossing face and a complete two-ring
            # stencil. Relaxation of a scaled plane is an analytic scalar ODE.
            interior = (np.max(np.abs(points), axis=1) <= 2) & (np.abs(exact) < 2.5 * h / np.sqrt(14))
            self.assertGreater(interior.sum(), 12)
            source = wp.array(2 * exact, wp.float64, device=device)
            result = sv.subcell_redistance(grid, source, band=5, voxel_size=h, iterations=2)
            np.testing.assert_allclose(result.numpy()[interior], exact[interior] * (1 + 0.6**2), atol=1e-14)

    def test_smoothing_channels_and_boundaries(self):
        for device in wp.get_devices():
            grid = sv.build_from_voxels(wp.array([[-9, 0, 0], [-8, 0, 0]], wp.vec3i, device=device))
            x = sv.active_voxels(grid).numpy()[:, 0]
            data = np.column_stack((x + 8.3, 0.2 * x + 1.25, np.ones(len(x))))
            seed = np.array([[0.31, -1, 2], [1.3, 0.42, -0.7]])
            raw = wp.array(np.repeat(data, 2, axis=1), wp.float64, device=device)
            field = raw[:, ::2]
            field.requires_grad = True
            with wp.Tape() as identity_tape:
                copy = sv.laplacian_smooth(grid, field, iterations=0)
            identity_tape.backward(grads={copy: wp.array(seed, wp.float64, device=device)})
            np.testing.assert_array_equal(copy.numpy(), data)
            np.testing.assert_array_equal(field.grad.numpy(), seed)
            identity_tape.zero()
            for boundary in (None, 0.0, 2.7):
                for taubin in (False, True):
                    expected, adj = data.copy(), seed.copy()
                    weights = (0.5, -0.53) if taubin else (1.0,)
                    for weight in weights:
                        ghost = expected if boundary is None else np.where(expected < 0, -boundary, boundary)
                        expected = (1 - weight) * expected + weight * (expected[::-1] + 5 * ghost) / 6
                    for weight in reversed(weights):
                        diagonal = 1 - weight + (5 * weight / 6 if boundary is None else 0)
                        adj = diagonal * adj + weight * adj[::-1] / 6
                    with wp.Tape() as tape:
                        output = sv.laplacian_smooth(grid, field, taubin=taubin, boundary_value=boundary)
                    tape.backward(grads={output: wp.array(seed, wp.float64, device=device)})
                    np.testing.assert_allclose(output.numpy(), expected, atol=1e-14)
                    np.testing.assert_allclose(field.grad.numpy(), adj, atol=1e-14)
                    tape.zero()

    def test_validation_empty_and_zero_iterations(self):
        for device in wp.get_devices():
            grid = sv.build_from_voxels(wp.empty(0, wp.vec3i, device=device))
            data = wp.empty(0, wp.float32, device=device)
            self.assertEqual(len(sv.subcell_redistance(grid, data)), 0)
            self.assertEqual(len(sv.laplacian_smooth(grid, data)), 0)
            for kwargs in ({"iterations": 0}, {"voxel_size": 0}, {"order": 4}, {"band": 0}):
                with self.assertRaises(ValueError):
                    sv.subcell_redistance(grid, data, **kwargs)
            with self.assertRaises(ValueError):
                sv.laplacian_smooth(grid, data, boundary_value=-1)
