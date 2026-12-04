# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol.examples.affine_sampling import sample_world


def _samples(p):
    x, y, z = p.T
    return x + 0.25 * y - 0.5 * z + 0.125 * x * y + 0.0625 * y * z - 0.03125 * x * y * z


def _gradient(p):
    x, y, z = p.T
    return np.column_stack(
        (
            1 + 0.125 * y - 0.03125 * y * z,
            0.25 + 0.125 * x + 0.0625 * z - 0.03125 * x * z,
            -0.5 + 0.0625 * y - 0.03125 * x * y,
        )
    )


class TestAffineSampling(unittest.TestCase):
    def test_transformed_values_normals_and_finite_differences(self):
        local = np.array([[-5.25, 1.375, 2.125], [-0.375, 2.625, 4.125], [4.375, 5.125, 3.625]])
        leaves = np.array([[-1, 0, 0], [0, 0, 0]], dtype=np.int32)
        slots = (8 * leaves[:, None, :] + np.indices((8, 8, 8)).reshape(3, -1).T).reshape(-1, 3)
        frame = np.eye(4)
        origin = np.array([2.0**39, -(2.0**37), 2.0**35])
        frame[:3, 3] = origin
        transforms = (
            np.diag([0.5, 2.0, 4.0]),
            np.array([[0.125, -1.0, 0.25], [2.0, -0.5, 0.0], [0.0, 0.25, 0.75]]),
            np.array([[-1.5, 0.5, 0.25], [0.25, 2.0, 0.5], [0.0, -0.25, 0.75]]),
        )
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_blocks(wp.array(leaves, wp.vec3i, device=device), layout)
                field = sv.value_field(grid, wp.array(_samples(slots), float, device=device))
                for linear in transforms:
                    with self.subTest(device=str(device), layout=layout, determinant=np.linalg.det(linear)):
                        frame[:3, :3] = linear
                        inverse = wp.inverse(wp.mat44d(frame))
                        world = local @ linear.T + origin
                        points = wp.array(world, wp.vec3d, device=device, requires_grad=True)
                        values = wp.empty(len(world), float, device=device, requires_grad=True)
                        with wp.Tape() as tape:
                            wp.launch(
                                sample_world,
                                len(points),
                                [field, points, wp.vec3d(origin), inverse, values],
                                device=device,
                            )
                        tape.backward(grads={values: wp.ones_like(values)})
                        gradients = points.grad.numpy()
                        np.testing.assert_allclose(values.numpy(), _samples(local), atol=2e-6)
                        expected = _gradient(local) @ np.linalg.inv(linear)
                        np.testing.assert_allclose(gradients, expected, atol=2e-6)
                        # Use the derivative of sampled values at displaced world positions to check the outward normal.
                        step = 2.0**-5
                        deltas = np.vstack([np.eye(3), -np.eye(3)]) * step
                        probes = (world[None, :, :] + deltas[:, None, :]).reshape(-1, 3)
                        probe_values = wp.empty(len(probes), float, device=device)
                        wp.launch(
                            sample_world,
                            len(probes),
                            [field, wp.array(probes, wp.vec3d, device=device), wp.vec3d(origin), inverse, probe_values],
                            device=device,
                        )
                        y = probe_values.numpy().reshape(6, -1)
                        fd = (y[:3] - y[3:]).T / (2 * step)
                        np.testing.assert_allclose(gradients, fd, atol=1e-4)
                        np.testing.assert_allclose(
                            gradients / np.linalg.norm(gradients, axis=1, keepdims=True),
                            fd / np.linalg.norm(fd, axis=1, keepdims=True),
                            atol=1e-4,
                        )

    def test_subvoxel_positions_at_lattice_extents(self):
        leaves = np.int32([[2**21, 0, 0], [-(2**28), 0, 0], [2**28 - 1, 0, 0]])
        x = np.array([2.0**24 + 0.5, -(2.0**31) - 0.5, 2.0**31 - 0.75, 2.0**31])
        origin = wp.vec3d(2.0**40, 0.0, 0.0)
        frame = wp.mat44d(np.diag([-2.0, 1.0, 1.0, 1.0]))
        world = np.column_stack((2.0**40 - 2 * x, np.full(4, 3.5), np.full(4, 2.5)))
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_blocks(wp.array(leaves, wp.vec3i, device=device), layout)
                data = np.tile(np.repeat(np.arange(8, dtype=np.float32), 64), 3)
                field = sv.value_field(grid, wp.array(data, device=device), 8)
                points = wp.array(world, wp.vec3d, device=device, requires_grad=True)
                values = wp.empty(4, float, device=device, requires_grad=True)
                with wp.Tape() as tape:
                    wp.launch(sample_world, 4, [field, points, origin, wp.inverse(frame), values], device=device)
                tape.backward(grads={values: wp.ones_like(values)})
                np.testing.assert_array_equal(values.numpy(), [0.5, 4.0, 7.25, 8.0])
                np.testing.assert_array_equal(points.grad.numpy()[:, 0], [-0.5, 4.0, -0.5, 0.0])

    def test_anisotropic_surface_distance_units(self):
        for device in wp.get_devices():
            frame = wp.mat44d(np.diag([0.5, 4.0, 1.0, 1.0]))
            field = sv.level_set_sphere(6, device=device)
            # Each query is half an index voxel outside a principal-axis endpoint.
            world = wp.array([[3.25, 0, 0], [0, 26, 0]], wp.vec3d, device=device)
            values = wp.empty(2, float, device=device)
            wp.launch(sample_world, 2, [field, world, wp.vec3d(0.0), wp.inverse(frame), values], device=device)
            np.testing.assert_array_equal(values.numpy(), [0.5, 0.5])
            np.testing.assert_array_equal(world.numpy()[:2, :2].diagonal() - [3.0, 24.0], [0.25, 2.0])
