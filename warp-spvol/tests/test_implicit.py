# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest
from itertools import pairwise

import numpy as np
import warp as wp

import warp_spvol as sv


class TestImplicit(unittest.TestCase):
    def test_device_level_first_root_and_shared_adjoint(self):
        x, y, z = np.indices((8, 8, 8))
        samples = ((x - 0.25) * (y - 0.5) * (z - 0.75)).ravel()
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device), layout)
                field = sv.value_field(grid, wp.array(samples, float, device=device), 4.0)
                origins = wp.array([[0, 0, 0], [1, 1, 1], [-1, 3, 3]], wp.vec3d, device=device)
                directions = wp.array([[2, 2, 2], [-0.5, -0.5, -0.5], [1, 0, 0]], wp.vec3d, device=device)
                args = (field, origins, directions, (0, 0, 0), (1, 1, 1))
                for dtype in (wp.float32, wp.float64):
                    with self.subTest(device=device, layout=layout, dtype=dtype):
                        level = wp.zeros(1, dtype=dtype, device=device, requires_grad=True)
                        with wp.Tape() as tape:
                            t = sv.intersect_isosurface(*args, level)
                        np.testing.assert_allclose(t.numpy(), [0.125, 0.5, -1], rtol=1e-14)
                        cotangent = wp.array([2.0, -3.0, 17.0], wp.float64, device=device)
                        tape.backward(grads={t: cotangent})
                        # The cubic has slope 1/8 at the first root in either direction.
                        np.testing.assert_allclose(level.grad.numpy(), [2.0 * 4.0 + 3.0 * 16.0], rtol=1e-12)
                        h = 2.0**-18
                        sides = [sv.intersect_isosurface(*args, sign * h).numpy() for sign in (-1, 1)]
                        np.testing.assert_allclose((sides[1] - sides[0]) / (2 * h), [4.0, -16.0, 0.0], rtol=1e-6)

    def test_device_level_signed_interior_and_plateaus(self):
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.empty(0, wp.vec3i, device=device), "hash")
            field = sv.value_field(
                grid,
                wp.empty(0, float, device=device),
                3,
                tile_signs=wp.full(1, -1, wp.int8, device=device),
                tile_origin=(0, 0, 0),
                tile_shape=(1, 1, 1),
            )
            origins = wp.array([[-9, 2, 2], [2, 2, 2]], wp.vec3d, device=device)
            directions = wp.full(2, wp.vec3d(1, 0, 0), device=device)
            args = (field, origins, directions, (-8, 0, 0), (10, 8, 8))
            for value, times, slopes in ((0.0, [8.5, 5.5], [-1 / 6, 1 / 6]), (3.0, [1.0, 6.0], [0, 1 / 6])):
                level = wp.full(1, value, wp.float64, device=device, requires_grad=True)
                with wp.Tape() as tape:
                    out = sv.intersect_isosurface(*args, level)
                np.testing.assert_array_equal(out.numpy(), times)
                np.testing.assert_array_equal(sv.intersect_isosurface(*args, value).numpy(), times)
                tape.backward(grads={out: wp.array([2.0, 3.0], wp.float64, device=device)})
                np.testing.assert_allclose(level.grad.numpy(), [2 * slopes[0] + 3 * slopes[1]], atol=1e-15)
            for value in (np.nan, np.inf):
                bad = wp.full(1, value, wp.float64, device=device)
                np.testing.assert_array_equal(sv.intersect_isosurface(*args, bad).numpy(), [np.nan, np.nan])
            for bad in (wp.empty(0, float, device=device), wp.zeros(1, int, device=device)):
                with self.assertRaisesRegex(ValueError, "level array"):
                    sv.intersect_isosurface(*args, bad)

    def test_device_level_stationary_contact_and_tiny_ray(self):
        x, y, _ = np.indices((8, 8, 8))
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device))
            origins = wp.zeros(1, wp.vec3d, device=device)
            for values, direction, expected_time, adjoint in (
                ((x - 0.5) * (y - 0.5), (1, 1, 0), 0.5, 0),
                (x * float(2**120), (2.0**-1030, 0, 0), 0, 2.0**910),
            ):
                field = sv.value_field(grid, wp.array(values.ravel(), float, device=device))
                rays = wp.full(1, wp.vec3d(*direction), device=device)
                level = wp.zeros(1, wp.float64, device=device, requires_grad=True)
                with wp.Tape() as tape:
                    out = sv.intersect_isosurface(field, origins, rays, (0, 0, 0), (1, 1, 1), level)
                np.testing.assert_array_equal(out.numpy(), [expected_time])
                tape.backward(grads={out: wp.ones_like(out)})
                np.testing.assert_array_equal(level.grad.numpy(), [adjoint])

    def test_level_uses_inactive_slot_signs_and_live_cuda_domain(self):
        def evaluate(args, level, cot):
            level.grad.zero_()
            with wp.Tape() as tape:
                out = sv.intersect_isosurface(*args, level)
            tape.backward(grads={out: cot})
            return out

        for device in wp.get_devices():
            grid = sv.build_grid(wp.zeros(1, wp.vec3i, device=device), wp.zeros(512, bool, device=device))
            field = sv.value_field(grid, wp.zeros(512, float, device=device), 1.0)
            signs = np.zeros(16, np.uint32)
            signs[0] = 1
            field._negative_slots = wp.array(signs, wp.uint32, device=device)
            origins = wp.array([[-2, 0, 0]], wp.vec3d, device=device)
            directions = wp.array([[1, 0, 0]], wp.vec3d, device=device)
            args = (field, origins, directions, (-3, 0, 0), (2, 1, 1))
            level = wp.zeros(1, wp.float64, device=device, requires_grad=True)
            cot = wp.ones_like(level, requires_grad=False)

            out = evaluate(args, level, cot)
            if device.is_cuda:
                with wp.ScopedCapture(device=device) as capture:
                    out = evaluate(args, level, cot)
            for value, time, derivative in ((0.0, 1.5, -0.5), (1.0, 0.0, 0.0), (2.0, -1.0, 0.0), (0.5, 1.25, -0.5)):
                level.fill_(value)
                if device.is_cuda:
                    wp.capture_launch(capture.graph)
                else:
                    out = evaluate(args, level, cot)
                np.testing.assert_array_equal(out.numpy(), [time])
                np.testing.assert_array_equal(level.grad.numpy(), [derivative])
                np.testing.assert_array_equal(sv.intersect_isosurface(*args, value).numpy(), [time])

    def test_steep_field_and_fast_ray_origin_adjoint(self):
        x = np.indices((8, 8, 8))[0]
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device))
            field = sv.value_field(grid, wp.array((x * 2.0**120).ravel(), float, device=device))
            origin = wp.array([[0.25, 0.25, 0.25]], wp.vec3d, device=device, requires_grad=True)
            for speed, cotangent in ((2.0**1000, 1.0), (2.0**880, 2.0**-100)):
                direction = wp.full(1, wp.vec3d(speed, 0, 0), device=device)
                origin.grad.zero_()
                with wp.Tape() as tape:
                    out = sv.intersect_isosurface(field, origin, direction, (0, 0, 0), (1, 1, 1), 2.0**119)
                np.testing.assert_array_equal(out.numpy(), [0.25 / speed])
                tape.backward(grads={out: wp.full(1, cotangent, wp.float64, device=device)})
                np.testing.assert_array_equal(origin.grad.numpy(), [[-cotangent / speed, 0, 0]])

    def test_large_level_preserves_small_residuals_and_motion(self):
        x, y, z = np.indices((8, 8, 8))
        large = 2.0**60
        # On y=0 the field is constant. On y=1 the corner values are small
        # enough that subtracting half the large value rounds them all away.
        data = np.where(y == 0, large, x + 2 * z - 0.375)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device), layout)
                    values = wp.array(data.ravel(), float, device=device, requires_grad=True)
                    field = sv.value_field(grid, values)
                    level = wp.full(1, large / 2, wp.float64, device=device, requires_grad=True)
                    # Horizontal rays at y=.5 have residuals (x-.375)/2 or
                    # (x+1.125)/2. One crosses and the other is strictly positive.
                    o = wp.array(
                        [[0, 0.5, 0], [0, 0.5, 0.75], [0.25, 0, 0.75]], wp.vec3d, device=device, requires_grad=True
                    )
                    d = wp.array([[1, 0, 0], [1, 0, 0], [0, 2, 0]], wp.vec3d, device=device, requires_grad=True)
                    args = (field, o, d, (0, 0, 0), (1, 1, 1))
                    with wp.Tape() as tape:
                        times = sv.intersect_isosurface(*args, level)
                    delta = large - (0.25 + 2 * 0.75 - 0.375)
                    height = (large / 2) / delta
                    t = height / 2
                    np.testing.assert_array_equal(times.numpy(), [0.375, -1, t])
                    np.testing.assert_array_equal(sv.intersect_isosurface(*args, large / 2).numpy(), times.numpy())
                    tape.backward(grads={times: wp.array([0, 0, 1], wp.float64, device=device)})
                    grad = np.array([height, -delta, 2 * height]) / (2 * delta)
                    np.testing.assert_allclose(o.grad.numpy()[2], grad, atol=0, rtol=1e-14)
                    np.testing.assert_allclose(d.grad.numpy()[2], t * grad, atol=0, rtol=1e-14)
                    np.testing.assert_allclose(level.grad.numpy(), [-1 / (2 * delta)], atol=0, rtol=1e-14)
                    cx, cy, cz = np.indices((2, 2, 2))
                    weights = np.where(cx, 0.25, 0.75) * np.where(cy, height, 1 - height) * np.where(cz, 0.75, 0.25)
                    expected = np.zeros_like(data)
                    expected[:2, :2, :2] = weights / (2 * delta)
                    np.testing.assert_allclose(values.grad.numpy(), expected.ravel(), atol=0, rtol=1e-6)

                    # Along (t,.5,t), the restricted residual is a small
                    # quadratic although every large-face threshold residual
                    # is O(2^60). Distinguish two roots, a tangent and a miss.
                    o = wp.array([[0, 0.5, 0]], wp.vec3d, device=device)
                    d = wp.array([[1, 0, 1]], wp.vec3d, device=device)
                    for offset, expected_t in ((-1 / 64, 0.375), (0, 0.5), (1 / 64, -1)):
                        samples = np.where(y == 0, large, (x - 0.5) * (z - 0.5) + offset)
                        field = sv.value_field(grid, wp.array(samples.ravel(), float, device=device))
                        t = sv.intersect_isosurface(field, o, d, (0, 0, 0), (1, 1, 1), large / 2)
                        np.testing.assert_array_equal(t.numpy(), [expected_t])

                    # Opposing faces also cancel when the threshold is zero.
                    # The first blend can round away the small z=1 samples
                    # before the two large y faces cancel in the second blend.
                    o = wp.array([[0, 0.5, 0.5]], wp.vec3d, device=device, requires_grad=True)
                    d = wp.array([[1, 0, 0]], wp.vec3d, device=device)
                    for threshold in (0, 1):
                        samples = np.where(z == 0, np.where(y == 0, large, -large), x + 2 * threshold - 0.375)
                        field = sv.value_field(grid, wp.array(samples.ravel(), float, device=device))
                        o.grad.zero_()
                        with wp.Tape() as tape:
                            t = sv.intersect_isosurface(field, o, d, (0, 0, 0), (1, 1, 1), threshold)
                        np.testing.assert_array_equal(t.numpy(), [0.375])
                        tape.backward(grads={t: wp.ones_like(t)})
                        np.testing.assert_array_equal(o.grad.numpy(), [[-1, 2 * large, -4 * threshold]])

    def test_first_hit_before_unresolved_suffix(self):
        limit = 2**53
        x = np.indices((8, 8, 8), dtype=np.float32)[0]
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    leaves = wp.array([[0, 0, 0], [1, 0, 0]], wp.vec3i, device=device)
                    grid = sv.build_blocks(leaves, layout)
                    field = sv.value_field(grid, wp.array(np.concatenate((x, x + 8)).ravel(), device=device), 32)
                    o = wp.array([[-(limit - 4), 0, 0]], wp.vec3d, device=device)
                    d = wp.array([[1, 0, 0]], wp.vec3d, device=device)
                    for end in (5, 12):
                        for level, expected in ((2, limit - 2), (4, limit), (2.5, np.nan), (5, np.nan)):
                            actual = sv.intersect_isosurface(field, o, d, (0, 0, 0), (end, 1, 1), level=level)
                            np.testing.assert_array_equal(actual.numpy(), [expected])

    def test_multiple_crossings_and_tangent(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device), layout)
                x, y, z = np.indices((8, 8, 8))
                r = 2.0**-26
                cases = [
                    ((x - r) * (y - r) / (r * r) + 0.25, [-1, -1, -1]),
                    ((1 - x - r) * (1 - y - r) / (r * r) + 0.25, [-1, -1, -1]),
                    ((x - 0.25) * (y - 0.75), [0.25, 0.25, 0.25]),
                    ((x - 0.25) * (y - 0.5) * (z - 0.75), [0.25, 0.25, 0.0]),
                    ((x - 0.5) * (y - 0.5), [0.5, 0.5, 0.0]),
                    ((x - 0.5) * (y - 0.5) + 2**-20, [-1, -1, -1]),
                    ((x - 0.5) * (y - 0.5) - 2**-22, [0.5 - 2**-11, 0.5 - 2**-11, 2**-11]),
                ]
                for samples, expected in cases:
                    field = sv.value_field(grid, wp.array(samples.ravel(), float, device=device))
                    origins = wp.array([[0, 0, 0], [1, 1, 1], [0.5, 0.5, 0.5]], wp.vec3d, device=device)
                    directions = wp.array([[1, 1, 1], [-1, -1, -1], [1, 1, 1]], wp.vec3d, device=device)
                    with self.subTest(device=device, layout=layout, expected=expected):
                        t = sv.intersect_isosurface(field, origins, directions, (0, 0, 0), (1, 1, 1))
                        np.testing.assert_allclose(t.numpy(), expected, atol=1e-13)

    def test_zero_support_corners_do_not_change_contacts_or_transverse_gradients(self):
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device))
            x, y, z = np.indices((8, 8, 8))
            origin = wp.zeros(1, wp.vec3d, device=device, requires_grad=True)
            direction = wp.array([[1, 1, 0]], wp.vec3d, device=device)
            for plane, expected in (((x - 0.5) * (y - 0.5) + 1 / 64, -1), (x - 0.5, 0.5)):
                data = np.where(z == 0, plane, float(2**90))
                field = sv.value_field(grid, wp.array(data.ravel(), float, device=device))
                with wp.Tape() as tape:
                    t = sv.intersect_isosurface(field, origin, direction, (0, 0, 0), (1, 1, 1))
                np.testing.assert_array_equal(t.numpy(), [expected])
                if expected > 0:
                    tape.backward(grads={t: wp.ones_like(t)})
                    np.testing.assert_array_equal(origin.grad.numpy()[0], [-1, 0, -float(2**90)])

    def test_small_transverse_root_and_field_derivative(self):
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device))
            x, y, _ = np.indices((8, 8, 8))
            samples = wp.array((x * y - 2.0**-120).ravel(), float, device=device, requires_grad=True)
            field = sv.value_field(grid, samples)
            origin = wp.zeros(1, wp.vec3d, device=device)
            direction = wp.array([[1, 1, 0]], wp.vec3d, device=device)
            with wp.Tape() as tape:
                t = sv.intersect_isosurface(field, origin, direction, (0, 0, 0), (1, 1, 1))
            tape.backward(grads={t: wp.ones_like(t)})
            np.testing.assert_allclose(t.numpy(), [2.0**-60], atol=0, rtol=1e-14)
            np.testing.assert_allclose(samples.grad.numpy()[0], -(2.0**59), atol=0, rtol=1e-7)

    def test_final_cell_uses_exterior_across_integer_boundary(self):
        last = 2**31 - 1
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_blocks(wp.array([[last >> 3, 0, 0]], wp.vec3i, device=device), layout)
                values = wp.full(512, -1.0, float, device=device, requires_grad=True)
                # A signed tile at the opposite end would create a false miss
                # if a +x corner at 2**31 wrapped back to -2**31.
                field = sv.value_field(
                    grid,
                    values,
                    1.0,
                    tile_signs=wp.full(1, -1, wp.int8, device=device),
                    tile_origin=(-(2**28), 0, 0),
                    tile_shape=(1, 1, 1),
                )
                origin = wp.array([[last, 2.25, 3.5]], wp.vec3d, device=device, requires_grad=True)
                direction = wp.array([[1.0, 0, 0]], wp.vec3d, device=device)
                with wp.Tape() as tape:
                    hit = sv.intersect_isosurface(field, origin, direction, (last, 2, 3), (last + 1, 3, 4))
                np.testing.assert_array_equal(hit.numpy(), [0.5])
                tape.backward(grads={hit: wp.ones_like(hit)})
                np.testing.assert_array_equal(origin.grad.numpy(), [[-1, 0, 0]])
                self.assertAlmostEqual(float(values.grad.numpy().sum()), -0.25)

    def test_signed_tiles_and_sparse_gaps(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_blocks(wp.empty(0, wp.vec3i, device=device), layout)
                field = sv.value_field(
                    grid,
                    wp.empty(0, float, device=device),
                    2,
                    tile_signs=wp.array([-1], wp.int8, device=device),
                    tile_origin=(-1, 0, 0),
                    tile_shape=(1, 1, 1),
                )
                starts = [[-1500, 4, 2], [120, 4, 2], [-5, 4, 2], [-50, -4, 2], [-5, 4, 2], [-50, 0, 4]]
                rays = [[2, 0, 0], [-2, 0, 0], [0.25, 0, 0], [1, 0, 0], [0, 0, 0], [1, 0.1, 0.01]]
                t = sv.intersect_isosurface(
                    field,
                    wp.array(starts, wp.vec3, device=device),
                    wp.array(rays, wp.vec3, device=device),
                    (-2048, -8, -8),
                    (200, 8, 8),
                )
                np.testing.assert_allclose(t.numpy(), [(1500 - 8.5) / 2, 120.5 / 2, 18, -1, -1, 41.5])

    def test_large_tree_skip_stops_at_signed_tile(self):
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.array([[-4096, 0, 0], [0, 0, 0]], wp.vec3i, device=device))
            values = wp.ones(1024, float, device=device)
            starts = wp.array([[-32768, 4, 4], [-32768, 12, 4]], wp.vec3, device=device)
            directions = wp.full(2, wp.vec3(1, 0, 0), device=device)
            field = sv.value_field(
                grid,
                values,
                1,
                tile_signs=wp.full(1, -1, wp.int8, device=device),
                tile_origin=(-2048, 0, 0),
                tile_shape=(1, 1, 1),
            )
            t = sv.intersect_isosurface(field, starts, directions, (-32768, 0, 0), (7, 16, 7))
            np.testing.assert_array_equal(t.numpy(), [16383.5, -1])

    def test_transverse_gradients(self):
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device))
            x, y, z = np.indices((8, 8, 8))
            samples = (2 * x + 3 * y - z - 1.25).astype(np.float32).ravel()
            values = wp.array(samples, device=device, requires_grad=True)
            field = sv.value_field(grid, values)
            start = wp.array([[0.125, 0.125, 0.125]], wp.vec3d, device=device, requires_grad=True)
            direction = wp.array([[0.5, 0.125, 0.125]], wp.vec3d, device=device, requires_grad=True)
            with wp.Tape() as tape:
                t = sv.intersect_isosurface(field, start, direction, (0, 0, 0), (1, 1, 1))
            tape.backward(grads={t: wp.ones_like(t)})
            np.testing.assert_allclose(t.numpy(), [0.6], atol=1e-14)
            normal = np.array([2, 3, -1.0])
            np.testing.assert_allclose(start.grad.numpy()[0], -normal / 1.25)
            np.testing.assert_allclose(direction.grad.numpy()[0], -0.6 * normal / 1.25)
            step = 2**-10
            index = 64

            perturbed = []
            for sign in (-1, 1):
                data = samples.copy()
                data[index] += sign * step
                other = sv.value_field(grid, wp.array(data, device=device))
                perturbed.append(sv.intersect_isosurface(other, start, direction, (0, 0, 0), (1, 1, 1)).numpy()[0])

            self.assertAlmostEqual(values.grad.numpy()[index], (perturbed[1] - perturbed[0]) / (2 * step), delta=2e-6)

    def test_masked_seams_misses_and_stationary_gradients(self):
        for device in wp.get_devices():
            x, y, _ = np.indices((8, 8, 8))
            grid = sv.build_grid(wp.zeros(1, wp.vec3i, device=device), wp.array((x == 7).ravel(), device=device))
            field = sv.value_field(grid, wp.full(512, -3, float, device=device), 1)
            starts = [[4, 4, 4], [10, 4, 4], [7, 4, 4], [7, 8, 4], [7, 4, 4], [np.nan, 1, 1]]
            dirs = [[1, 0, 0], [-1, 0, 0], [-1, 0, 0], [1, 0, 0], [0, 0, 0], [0, 1, 0]]
            t = sv.intersect_isosurface(
                field,
                wp.array(starts, wp.vec3, device=device),
                wp.array(dirs, wp.vec3, device=device),
                (0, -1, -1),
                (15, 10, 10),
                level=-1,
            )
            np.testing.assert_array_equal(t.numpy(), [2.5, 2.5, 0.5, -1, -1, -1])
            grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device))
            values = wp.array(((x - 0.5) * (y - 0.5)).ravel(), float, device=device, requires_grad=True)
            origins = wp.array([[0, 0, 0], [12, 12, 12]], wp.vec3d, device=device, requires_grad=True)
            directions = wp.array([[1, 1, 1], [1, 1, 1]], wp.vec3d, device=device)
            with wp.Tape() as tape:
                t = sv.intersect_isosurface(sv.value_field(grid, values), origins, directions, (0, 0, 0), (1, 1, 1))
            np.testing.assert_array_equal(t.numpy(), [0.5, -1])
            tape.backward(grads={t: wp.ones_like(t)})
            np.testing.assert_array_equal(origins.grad.numpy(), 0)
            np.testing.assert_array_equal(values.grad.numpy(), 0)

    def test_parameter_range_and_empty_queries(self):
        for device in wp.get_devices():
            high = 2**31 - 1
            grid = sv.build_blocks(wp.array([[high >> 3, 0, 0]], wp.vec3i, device=device))
            x = np.indices((8, 8, 8), dtype=np.float32)[0]
            field = sv.value_field(grid, wp.array((x - 0.625).ravel(), device=device), 1)
            origins = wp.array([[high - 7, 0, 0]] * 4, wp.vec3d, device=device)
            directions = wp.array([[1, 0, 0], [1e300, 0, 0], [1e-320, 0, 0], [np.inf, 0, 0]], wp.vec3d, device=device)
            args = (field, origins, directions, (high - 7, 0, 0), (high, 1, 1))
            t = sv.intersect_isosurface(*args).numpy()
            np.testing.assert_allclose(t, [0.625, 0.625e-300, np.nan, -1], atol=0, rtol=2e-15)
            empty = wp.empty(0, wp.vec3, device=device)
            self.assertEqual(len(sv.intersect_isosurface(field, empty, empty, (0, 0, 0), (1, 1, 1))), 0)
            with self.assertRaisesRegex(ValueError, "same shape"):
                sv.intersect_isosurface(field, empty, directions, (0, 0, 0), (1, 1, 1))
            with self.assertRaisesRegex(ValueError, "finite level"):
                sv.intersect_isosurface(*args, level=np.nan)

    def test_random_oblique_rays_against_polynomial_oracle(self):
        rng = np.random.default_rng(472118)
        n = 180
        starts = rng.uniform(-2, 9, (n, 3))
        directions = rng.uniform(-1, 1, (n, 3))
        samples = rng.normal(size=(8, 8, 8)).astype(np.float32)
        samples[4, 3, 2] = np.nan
        # Independently enumerate every lattice-plane crossing, fit a cubic from
        # four tensor-product evaluations per cell, and solve its companion matrix.
        nodes = np.array([0, 1 / 3, 2 / 3, 1])
        vandermonde = np.polynomial.polynomial.polyvander(nodes, 3)
        expected = np.full(n, -1.0)
        for ray, (origin, direction) in enumerate(zip(starts, directions, strict=True)):
            cuts = np.unique(np.maximum(0, (np.arange(8)[:, None] - origin) / direction))
            for lo, hi in pairwise(cuts):
                cell = np.floor(origin + (lo + hi) * 0.5 * direction).astype(int)
                if np.min(cell) < 0 or np.max(cell) >= 7:
                    continue
                q = origin + (lo + (hi - lo) * nodes[:, None]) * direction - cell
                vals = np.zeros(4)
                for i, j, k in np.ndindex(2, 2, 2):
                    v = samples[cell[0] + i, cell[1] + j, cell[2] + k]
                    vals += (
                        v
                        * (q[:, 0] if i else 1 - q[:, 0])
                        * (q[:, 1] if j else 1 - q[:, 1])
                        * (q[:, 2] if k else 1 - q[:, 2])
                    )
                if not np.isfinite(vals).all():
                    continue
                roots = np.polynomial.polynomial.polyroots(np.linalg.solve(vandermonde, vals))
                inside = [r.real for r in roots if abs(r.imag) < 1e-10 and 0 <= r.real <= 1]
                if inside:
                    expected[ray] = lo + (hi - lo) * min(inside)
                    break
        self.assertGreater(np.count_nonzero(expected >= 0), 30)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device), layout)
                field = sv.value_field(grid, wp.array(samples.ravel(), device=device))
                t = sv.intersect_isosurface(
                    field,
                    wp.array(starts, wp.vec3d, device=device),
                    wp.array(directions, wp.vec3d, device=device),
                    (0, 0, 0),
                    (7, 7, 7),
                )
                np.testing.assert_allclose(t.numpy(), expected, atol=2e-12)
