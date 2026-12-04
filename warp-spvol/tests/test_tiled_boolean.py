# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol.examples import tiled_material as mat
from warp_spvol.examples.tiled_boolean import combine_material_masks


@wp.kernel(enable_backward=False)
def _read(field: mat.TiledMaterial, points: wp.array[wp.vec3i], result: wp.array[wp.vec2i]):
    i = wp.tid()
    result[i] = mat.material_at(field, points[i])


class TestMaterialBooleans(unittest.TestCase):
    def test_negative_root_with_leaf_cut_and_nested_edit(self):
        for dev in wp.get_devices():

            def array(data, dtype, device=dev):
                return wp.array(data, dtype, device=device)

            empty = (wp.empty(0, wp.vec3i, device=dev), wp.empty(0, wp.vec2i, device=dev))
            # A fills a negative root, with an inactive 128-wide cavity. B fills
            # this cavity, except for a leaf in which only its final voxel is active.
            a_layers = (
                (array([[-4096, 0, 0]], wp.vec3i), array([[0, 1]], wp.vec2i)),
                (array([[-128, 0, 0]], wp.vec3i), array([[1, 0]], wp.vec2i)),
                empty,
            )
            b_layers = (empty, (array([[-128, 0, 0]], wp.vec3i), array([[1, 1]], wp.vec2i)), empty)
            flags = np.zeros(512, bool)
            flags[-1] = True
            a = mat.tiled_material(a_layers, sv.build_blocks(empty[0], "hash"), wp.empty(0, int, device=dev), 2)
            leaf = sv.build_grid(array([[-1, 0, 0]], wp.vec3i), array(flags, bool), "tree")
            b = mat.tiled_material(b_layers, leaf, wp.zeros(512, int, device=dev), 2)
            coords = array([[-4096, 0, 0], [-124, 0, 0], [-8, 0, 0], [-1, 7, 7], [0, 7, 7]], wp.vec3i)
            probe = wp.empty(len(coords), wp.vec2i, device=dev)
            for name, volume, hits in (
                ("union", 4096**3 - 511, [1, 1, 0, 1, 0]),
                ("intersection", 0, [0, 0, 0, 0, 0]),
                ("difference", 4096**3 - 128**3, [1, 0, 0, 0, 0]),
            ):
                with self.subTest(op=name, device=dev):
                    out = combine_material_masks(a, b, name)
                    self.assertFalse(out.leaves.directory.tree)
                    self.assertEqual(mat.material_weights(out).numpy().tolist(), [0, volume])
                    wp.launch(_read, len(coords), [out, coords, probe], device=dev)
                    np.testing.assert_array_equal(probe.numpy(), np.repeat(np.array(hits)[:, None], 2, axis=1))
            cut = combine_material_masks(combine_material_masks(a, b, "union"), b, "difference")
            self.assertEqual(mat.material_weights(cut).numpy().tolist(), [0, 4096**3 - 128**3])
            self.assertEqual(mat.material_weights(a).numpy().sum(), 4096**3 - 128**3)
            with self.assertRaisesRegex(ValueError, "operation"):
                combine_material_masks(a, b, "invalid")
