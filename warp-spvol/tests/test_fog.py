# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _sum(field: sv.ValueField, sites: wp.array[wp.vec3i], total: wp.array[float]):
    wp.atomic_add(total, 0, sv.read_value(field, sites[wp.tid()]))


class TestFog(unittest.TestCase):
    def test_mask_background_and_tape(self):
        # The signed tile at x=-2 is completely unallocated. In the leaf at x=-1,
        # inactive samples see its negative background and ignore the NaN payload.
        source_values = np.full(512, np.nan, dtype=np.float32)
        source_values[:5] = [-3, -1, 0, 1.0, -2]
        mask = np.arange(512) < 5
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    coords = wp.array([(-1, 0, 0)], wp.vec3i, device=device)
                    grid = sv.build_grid(coords, wp.array(mask, device=device), layout)
                    data = wp.array(source_values, device=device, requires_grad=True)
                    source = sv.value_field(
                        grid,
                        data,
                        2,
                        tile_origin=(-2, 0, 0),
                        tile_shape=(2, 1, 1),
                        tile_signs=wp.array([-1, -1], wp.int8, device=device),
                    )
                    q = [(-8, 0, i) for i in range(8)] + [(-16, 0, 0), (0, 0, 0)]
                    pts = wp.array(q, wp.vec3i, device=device)
                    loss = wp.zeros(1, float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        fog = sv.level_set_to_fog(source)
                        wp.launch(_sum, len(pts), [fog, pts], [loss], device=device)
                    self.assertEqual(fog.grid.active_count, 1023)
                    sites = set(map(tuple, sv.active_voxels(fog.grid).numpy()))
                    self.assertIn((-8, 0, 2), sites)
                    self.assertNotIn((-8, 0, 3), sites)
                    self.assertEqual(float(loss.numpy()[0]), 6.5)
                    tape.backward(loss)
                    expected = np.zeros(512, dtype=np.float32)
                    expected[1] = -0.5
                    np.testing.assert_array_equal(data.grad.numpy(), expected)

    def test_measure_signed_overrides_and_gradients(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                mask = np.arange(512) < 5
                data = np.full(512, np.nan, np.float32)
                data[:5] = [-3, -1.25, 0, 1, -2]
                grid = sv.build_grid(
                    wp.array([[-1, 0, 0]], wp.vec3i, device=device), wp.array(mask, device=device), layout
                )
                source = sv.value_field(
                    grid,
                    wp.array(data, device=device, requires_grad=True),
                    2.0,
                    tile_origin=(-2, 0, 0),
                    tile_shape=(2, 1, 1),
                    tile_signs=wp.array([-1, -1], wp.int8, device=device),
                )
                # One completely absent negative tile and two negative inactive slots in the stored tile.
                words = np.zeros(16, np.uint32)
                words[0] = (1 << 6) | (1 << 10)
                source._negative_slots = wp.array(words, device=device)
                with wp.Tape() as tape:
                    count, mass = sv.measure_fog(source)
                self.assertEqual(count.numpy()[0], 512 + 2 + 4)
                self.assertEqual(mass.numpy()[0], 512 + 2 + 2.625)
                tape.backward(loss=mass)
                expected = np.zeros(512, np.float32)
                expected[1] = -0.5
                np.testing.assert_array_equal(source.values.grad.numpy(), expected)
                materialized = sv.level_set_to_fog(source)
                self.assertEqual(materialized.grid.active_count, int(count.numpy()[0]))
                self.assertEqual(materialized.values.numpy().astype(float).sum(), mass.numpy()[0])

    def test_measure_large_implicit_count_and_tiny_explicit_density(self):
        n = (1 << 23) + 1
        for device in wp.get_devices():
            empty = sv.build_blocks(wp.empty(0, wp.vec3i, device=device), "hash")
            field = sv.value_field(
                empty,
                wp.empty(0, float, device=device),
                1.0,
                tile_shape=(n, 1, 1),
                tile_signs=wp.full(n, -1, wp.int8, device=device),
            )
            count, mass = sv.measure_fog(field)
            self.assertEqual(int(count.numpy()[0]), (1 << 32) + 512)
            self.assertEqual(float(mass.numpy()[0]), float(512 * n))
            grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device))
            data = np.ones(512, np.float32)
            data[0] = -(2.0**-120)
            explicit = sv.value_field(
                grid,
                wp.array(data, device=device),
                1.0,
                tile_shape=(1, 1, 1),
                tile_signs=wp.array([-1], wp.int8, device=device),
            )
            count, mass = sv.measure_fog(explicit)
            self.assertEqual(int(count.numpy()[0]), 1)
            self.assertEqual(float(mass.numpy()[0]), 2.0**-120)

    def test_solid_and_empty(self):
        xyz = np.indices((35, 35, 35), dtype=np.int32).reshape(3, -1).T - 17
        phi = np.linalg.norm(xyz.astype(float), axis=1) - 16
        expected = set(map(tuple, xyz[phi <= 0]))
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                solid = sv.level_set_sphere(16, half_width=3, layout=layout, device=device)
                fog = sv.level_set_to_fog(solid)
                self.assertEqual(set(map(tuple, sv.active_voxels(fog.grid).numpy())), expected)
                stats = sv.field_statistics(fog).numpy()[0]
                self.assertAlmostEqual(stats["mean"], np.clip(-phi[phi <= 0] / 3, 0, 1).mean(), places=7)
            empty = sv.build_blocks(wp.empty(0, wp.vec3i, device=device))
            data = wp.empty(0, float, device=device)
            self.assertEqual(sv.level_set_to_fog(sv.value_field(empty, data, 3)).grid.active_count, 0)
            with self.assertRaisesRegex(ValueError, "positive"):
                sv.level_set_to_fog(sv.value_field(empty, data, 0))
