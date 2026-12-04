# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol.examples import tiled_material as app


@wp.kernel
def _probe(field: app.TiledMaterial, xyz: wp.array[wp.vec3i], entries: wp.array[wp.vec2i]):
    i = wp.tid()
    entries[i] = app.material_at(field, xyz[i])


class TestTiledMaterial(unittest.TestCase):
    def test_nested_activity_and_learned_integral(self):
        for device in wp.get_devices():

            def vector(data, dtype, dev=device):
                return wp.array(np.asarray(data, dtype=np.int32), dtype, device=dev)

            layers = (
                (vector([[0, 0, 0], [-(2**31), 0, 0]], wp.vec3i), vector([[1, 1], [2, 0]], wp.vec2i)),
                (vector([[128, 0, 0]], wp.vec3i), vector([[3, 0]], wp.vec2i)),
                (vector([[128, 0, 0], [8, 0, 0]], wp.vec3i), vector([[1, 1], [4, 1]], wp.vec2i)),
            )
            rows = wp.full(512, 5, int, device=device)
            flags = np.zeros(512, bool)
            flags[[0, 511]] = True
            for layout in ("tree", "hash"):
                g = sv.build_grid(vector([[16, 0, 0]], wp.vec3i), wp.array(flags, device=device), layout)
                field = app.tiled_material(layers, g, rows, 6)
                queries = vector(
                    [
                        [1, 0, 1],
                        [4095, 1, 1],
                        [8, 0, 0],
                        [128, 0, 0],
                        [128, 0, 1],
                        [135, 7, 7],
                        [136, 0, 0],
                        [-(2**31), 0, 0],
                        [4096, 0, 0],
                    ],
                    wp.vec3i,
                )
                got = wp.empty(len(queries), wp.vec2i, device=device)
                wp.launch(_probe, len(got), [field, queries, got], device=device)
                np.testing.assert_array_equal(
                    got.numpy(), [[1, 1], [1, 1], [4, 1], [5, 1], [5, 0], [5, 1], [3, 0], [2, 0], [0, 0]]
                )
                weights = app.material_weights(field)
                expected = [0, 4096**3 - 128**3 - 512, 0, 0, 512, 2]
                np.testing.assert_array_equal(weights.numpy(), expected)
                values = wp.array([2.0, 1.0, 7.0, -1.0, 0.0, 3.0], wp.float64, device=device, requires_grad=True)
                with wp.Tape() as tape:
                    total = app.material_integral(weights, values)
                tape.backward(total)
                np.testing.assert_array_equal(values.grad.numpy(), expected)
                self.assertEqual(total.numpy()[0], expected[1] + 6)
                self.assertEqual(weights.numpy().sum(), 4096**3 - 128**3 + 2)

    def test_input_validation(self):
        device = "cpu"
        xyz = wp.empty(0, wp.vec3i, device=device)
        no_entries = wp.empty(0, wp.vec2i, device=device)
        empty = (xyz, no_entries)
        grid = sv.build_blocks(xyz)
        rows = wp.empty(0, int, device=device)

        def layer(c, a):
            return (wp.array(c, wp.vec3i, device=device), wp.array(a, wp.vec2i, device=device))

        for bad, message in (
            (layer([[1, 0, 0]], [[0, 0]]), "aligned"),
            (layer([[0, 0, 0]], [[1, 1]]), "rows"),
            (layer([[0, 0, 0]], [[0, 2]]), "activity"),
            (layer([[0, 0, 0]] * 2, [[0, 1]] * 2), "duplicate"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                app.tiled_material((bad, empty, empty), grid, rows, 1)
        with self.assertRaisesRegex(ValueError, "exterior"):
            app.tiled_material((empty,) * 3, grid, rows, 1, background_row=1)
        with self.assertRaisesRegex(ValueError, "three tile layers"):
            app.tiled_material((empty,), grid, rows, 1)
        single = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device))
        with self.assertRaisesRegex(ValueError, "invalid material row"):
            app.tiled_material((empty,) * 3, single, wp.full(512, -1, int, device=device), 1)
