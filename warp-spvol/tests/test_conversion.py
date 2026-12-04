# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _read(field: sv.ValueField, points: wp.array[wp.vec3i], out: wp.array[float]):
    i = wp.tid()
    out[i] = sv.read_value(field, points[i])


class TestConversion(unittest.TestCase):
    def test_aliases_and_background_snapshot(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    points = wp.array([(-8, 0, 0), (-1, 0, 0), (9, 2, 0)], wp.vec3i, device=device)
                    grid = sv.build_from_voxels(points, layout)
                    view = sv.index_map(grid, 2, wp.array([2, 1, 2], int, device=device))
                    features = wp.array([11, 3, -4], float, device=device, requires_grad=True)
                    coords = sv.active_voxels(grid).numpy()
                    probes = wp.array([*coords, (8, 2, 1), (900, 0, 0)], wp.vec3i, device=device)
                    observed = wp.empty(5, float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        field = sv.index_to_value(view, features)
                        wp.launch(_read, len(probes), [field, probes], [observed], device=device)
                        packed, rows = sv.value_to_index(field)
                    np.testing.assert_array_equal(observed.numpy(), [-4, 3, -4, -4, -4])
                    np.testing.assert_array_equal(rows.numpy(), [-4, 3, -4, -4])
                    self.assertIs(packed.grid.leaf_coords, grid.leaf_coords)
                    self.assertEqual(packed.background_row, 3)
                    tape.backward(grads={rows: wp.array([1, 2, 3, 4], float, device=device)})
                    np.testing.assert_array_equal(features.grad.numpy(), [0, 2, 4])
                    features.fill_(7)
                    wp.launch(_read, len(probes), [field, probes], [observed], device=device)
                    np.testing.assert_array_equal(observed.numpy(), [-4, 3, -4, -4, -4])

    def test_signed_inactive_slots_require_one_explicit_background(self):
        for device in wp.get_devices():
            mask = np.arange(512) == 5
            grid = sv.build_grid(wp.zeros(1, wp.vec3i, device=device), wp.array(mask, device=device))
            field = sv.value_field(grid, wp.full(512, 0.25, float, device=device), 2)
            words = np.zeros(16, np.uint32)
            words[0] = 1 << 3
            field._negative_slots = wp.array(words, device=device)
            with self.assertRaisesRegex(ValueError, "single background"):
                sv.value_to_index(field)
            view, rows = sv.value_to_index(field, background=-2)
            self.assertEqual(view.background_row, 1)
            np.testing.assert_array_equal(rows.numpy(), [0.25, -2])

    def test_open_range_signed_tiles_and_gradients(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    points = [(-8, 0, 0), (-7, 0, 0), (-6, 0, 0), (8, 0, 0), (31, 0, 0)]
                    grid = sv.build_from_voxels(wp.array(points, wp.vec3i, device=device), layout)
                    leaves = list(map(tuple, grid.leaf_coords.numpy()))
                    payload = np.full(512 * len(leaves), np.nan, dtype=np.float32)
                    slots = [512 * leaves.index((x >> 3, 0, 0)) + 64 * (x & 7) for x, _, _ in points]
                    payload[slots] = [-2, -0.5, 2, 1.25, np.nan]
                    data = wp.array(payload, device=device, requires_grad=True)
                    field = sv.value_field(
                        grid, data, 2, tile_signs=wp.array([-1], wp.int8, device=device), tile_shape=(1, 1, 1)
                    )
                    with self.assertRaisesRegex(ValueError, "single background"):
                        sv.value_to_index(field)
                    with wp.Tape() as tape:
                        view, values = sv.value_to_index(field, value_range=(-2, 2), background=17)
                    xyz = list(map(tuple, sv.active_voxels(view.grid).numpy()))
                    self.assertEqual(set(xyz), {(-7, 0, 0), (8, 0, 0)})
                    self.assertEqual(len(view.grid.leaf_coords), 2)
                    expected = dict(zip(points, payload[slots], strict=True))
                    np.testing.assert_array_equal(values.numpy(), [*(expected[p] for p in xyz), 17])
                    tape.backward(grads={values: wp.ones_like(values)})
                    adjoint = np.zeros_like(payload)
                    adjoint[np.array(slots)[[1, 3]]] = 1
                    np.testing.assert_array_equal(data.grad.numpy(), adjoint)
                    # A float64 endpoint can be closer than a float32 ulp to a resident value.
                    near, _ = sv.value_to_index(field, value_range=(-1, np.nextafter(-0.5, 0.0)), background=0)
                    self.assertEqual(near.grid.active_count, 1)

    def test_empty_and_invalid(self):
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.empty(0, wp.vec3i, device=device))
            mapping = sv.index_map(grid, 2)
            features = wp.array([9, 7, -3], float, device=device)
            field = sv.index_to_value(mapping, features)
            view, rows = sv.value_to_index(field, value_range=(-1, 1))
            self.assertEqual(view.grid.active_count, 0)
            np.testing.assert_array_equal(rows.numpy(), [-3])
            with self.assertRaisesRegex(ValueError, "increasing"):
                sv.value_to_index(field, value_range=(1, 1))
            with self.assertRaisesRegex(ValueError, "increasing"):
                sv.value_to_index(field, value_range=(0, np.nan))
            with self.assertRaisesRegex(ValueError, "float32 rows"):
                sv.index_to_value(mapping, features[:2])
