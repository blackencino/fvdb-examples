# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _probe(field: sv.ValueField, points: wp.array[wp.vec3i], samples: wp.array[float], active: wp.array[int]):
    i = wp.tid()
    samples[i] = sv.read_value(field, points[i])
    active[i] = int(sv.voxel_index(field.grid, points[i]) >= 0)


def _band(points, values, device, layout="tree", width=1.3, grad=False):
    leaves, inverse = np.unique(points >> 3, axis=0, return_inverse=True)
    slots = (inverse.reshape(-1) << 9) + ((points[:, 0] & 7) << 6) + ((points[:, 1] & 7) << 3) + (points[:, 2] & 7)
    data = np.full(512 * len(leaves), np.nan, np.float32)
    data[slots] = values
    flags = np.zeros(len(data), np.bool_)
    flags[slots] = True
    grid = sv.build_grid(wp.array(leaves, wp.vec3i, device=device), wp.array(flags, device=device), layout)
    return sv.value_field(grid, wp.array(data, device=device, requires_grad=grad), width), slots


class TestFlood(unittest.TestCase):
    def test_nested_and_disconnected_solids(self):
        origin = np.array([-34, -34, -34], np.int32)
        points = np.indices((91, 69, 69), np.int32).reshape(3, -1).T + origin
        r = np.linalg.norm(points, axis=1)
        shell = np.maximum(r - 30, 14 - r)
        sphere = np.linalg.norm(points - [43, 0, -12], axis=1) - 7.25
        phi = np.minimum(shell, sphere).astype(np.float32)
        band = np.abs(phi) < 1.3
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=str(device), layout=layout):
                    source, _ = _band(points[band], phi[band], device, layout)
                    result = sv.signed_flood_fill(source)
                    self.assertEqual(result.grid.active_count, source.grid.active_count)
                    self.assertIs(result.values, source.values)
                    q = wp.array(points, wp.vec3i, device=device)
                    v = wp.empty(len(q), float, device=device)
                    active = wp.empty(len(q), int, device=device)
                    wp.launch(_probe, len(q), [result, q], [v, active], device=device)
                    np.testing.assert_array_equal(v.numpy(), np.clip(phi, -np.float32(1.3), np.float32(1.3)))
                    np.testing.assert_array_equal(active.numpy(), band)
                    # These two whole missing leaves represent solid and cavity, respectively.
                    self.assertFalse(np.any(np.all(source.grid.leaf_coords.numpy() == [2, 0, 0], axis=1)))
                    self.assertFalse(np.any(np.all(source.grid.leaf_coords.numpy() == [0, 0, 0], axis=1)))

    def test_seven_sample_sphere_straddling_leaf_seam(self):
        center = np.array([3, 3, 8], np.int32)
        directions = np.vstack([np.zeros(3, np.int32), np.eye(3, dtype=np.int32), -np.eye(3, dtype=np.int32)])
        # Radius 1/4, band width 1. The center is the only negative sample and is active.
        values = np.array([-0.25, *([0.75] * 6)], np.float32)
        xyz = np.indices((8, 8, 16), np.int32).reshape(3, -1).T
        phi = (np.linalg.norm(xyz - center, axis=1) - 0.25).astype(np.float32)
        for device in wp.get_devices():
            field, _ = _band(center + directions, values, device, width=1)
            self.assertEqual(len(field.grid.leaf_coords), 2)
            filled = sv.signed_flood_fill(field)
            q = wp.array(xyz, wp.vec3i, device=device)
            samples = wp.empty(len(q), float, device=device)
            active = wp.empty(len(q), int, device=device)
            wp.launch(_probe, len(q), [filled, q], [samples, active], device=device)
            np.testing.assert_array_equal(samples.numpy(), np.clip(phi, -1, 1))
            np.testing.assert_array_equal(active.numpy(), np.abs(phi) < 1)

    def test_frozen_signs_and_value_gradient(self):
        q_np = np.indices((9, 9, 9), np.int32).reshape(3, -1).T - 4
        phi = (np.max(np.abs(q_np), axis=1) - 2.5).astype(np.float32)
        band = np.abs(phi) < 1
        for device in wp.get_devices():
            source, slots = _band(q_np[band], phi[band], device, "hash", width=1, grad=True)
            q = wp.array(q_np, wp.vec3i, device=device)
            v = wp.empty(len(q), float, device=device, requires_grad=True)
            active = wp.empty(len(q), int, device=device)
            with wp.Tape() as tape:
                result = sv.signed_flood_fill(source)
                wp.launch(_probe, len(q), [result, q], [v, active], device=device)
            weights = np.arange(len(q), dtype=np.float32) % 11 - 5
            tape.backward(grads={v: wp.array(weights, device=device)})
            expected = np.zeros(len(source.values), np.float32)
            expected[slots] = weights[band]
            np.testing.assert_array_equal(source.values.grad.numpy(), expected)
            np.testing.assert_array_equal(v.numpy(), np.clip(phi, -1, 1))

    def test_empty_invalid_and_lattice_limits(self):
        for device in wp.get_devices():
            grid = sv.build_grid(wp.zeros(1, wp.vec3i, device=device), wp.zeros(512, int, device=device))
            field = sv.value_field(grid, wp.full(512, np.nan, float, device=device), 1.0)
            result = sv.signed_flood_fill(field)
            self.assertEqual(result.grid.active_count, 0)
            self.assertEqual(len(result.tile_signs), 0)
            self.assertEqual(len(result._negative_slots), 0)
            for width in (0, -1, np.inf, np.nan):
                with self.assertRaisesRegex(ValueError, "positive finite background"):
                    sv.signed_flood_fill(sv.value_field(grid, field.values, width))
            p = np.array([[0, 0, i] for i in range(3)], np.int32)
            for values, message in (([1, -1, 1], "both endpoints"), ([1, np.nan, 1], "finite active")):
                # The first case is consistent along z alone but has a hole on its side.
                field, _ = _band(p, values, device)
                with self.assertRaisesRegex(ValueError, message):
                    sv.signed_flood_fill(field)
            p = np.array([[2**31 - 1, 1, 0], [-(2**31), -(2**31), 3]], np.int32)
            field, _ = _band(p, [1, 1], device, "hash")
            with self.assertRaisesRegex(ValueError, "32-bit leaf sign-table"):
                sv.signed_flood_fill(field)
            for x in (-(2**31), 2**31 - 1):
                field, _ = _band(np.array([[x, 0, 0]], np.int32), [0.25], device)
                self.assertEqual(sv.signed_flood_fill(field).grid.active_count, 1)
