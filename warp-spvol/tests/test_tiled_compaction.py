# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol.examples import tiled_material as mat
from warp_spvol.examples.tiled_boolean import combine_material_masks
from warp_spvol.examples.tiled_compaction import compact_material
from warp_spvol.examples.tiled_radiograph import material_projection, prepare_traversal


@wp.kernel(enable_backward=False)
def _read(field: mat.TiledMaterial, coords: wp.array[wp.vec3i], result: wp.array[wp.vec2i]):
    i = wp.tid()
    result[i] = mat.material_at(field, coords[i])


class TestMaterialCompaction(unittest.TestCase):
    def test_palette_and_activity_survive_leaf_promotion(self):
        for layout in ("tree", "hash"):
            for device in wp.get_devices():
                with self.subTest(layout=layout, device=device):

                    def array(data, dtype, dev=device):
                        return wp.array(data, dtype, device=dev)

                    # An inactive nonbackground row, a smallest-scale override equal
                    # to its parent, and a finest leaf with a single different last slot.
                    voxels = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]
                    activity = np.repeat([True, False, False, False], 512)
                    activity[-1] = True
                    rows = np.repeat([2, 2, 0, 2], 512).astype(np.int32)
                    rows[-2] = 3
                    leaves = sv.build_grid(array(voxels, wp.vec3i), array(activity, bool), layout)
                    root = (array([[0, 0, 0], [-4096, 0, 0]], wp.vec3i), array([[2, 1], [3, 0]], wp.vec2i))
                    upper = (array([[0, 0, 0]], wp.vec3i), array([[2, 1]], wp.vec2i))
                    lower = (
                        array([[0, 0, 0], [24, 0, 0], [32, 0, 0]], wp.vec3i),
                        array([[1, 0], [0, 1], [1, 1]], wp.vec2i),
                    )
                    original = mat.tiled_material((root, upper, lower), leaves, array(rows, int), 4, background_row=3)
                    xyz = np.indices((48, 8, 8)).reshape((3, -1)).T
                    points = array(np.vstack((xyz, [[-2147483648, 0, 0], [2147483647, 0, 0]])), wp.vec3i)
                    reference = wp.empty(len(points), wp.vec2i, device=device)
                    wp.launch(_read, len(points), [original, points, reference], device=device)
                    weights = mat.material_weights(original).numpy()
                    paths = (
                        array([[-1, 1.25, 2.5], [48, 7.5, 7.5]], wp.vec3d),
                        array([[48, 1.25, 2.5], [-1, 7.5, 7.5]], wp.vec3d),
                    )
                    density = array([1.0, 2.0, 3.0, 4.0], wp.float64)
                    rays = material_projection(prepare_traversal(original), *paths, density)[0].numpy()
                    field = compact_material(original)
                    for _ in range(2):
                        self.assertEqual(
                            [
                                field.root_tiles.grid.active_count,
                                field.upper_tiles.grid.active_count,
                                field.lower_tiles.grid.active_count,
                                len(field.leaves.leaf_coords),
                            ],
                            [1, 0, 3, 1],
                        )
                        out = wp.empty_like(reference)
                        wp.launch(_read, len(points), [field, points, out], device=device)
                        np.testing.assert_array_equal(out.numpy(), reference.numpy())
                        np.testing.assert_array_equal(mat.material_weights(field).numpy(), weights)
                        projected, _ = material_projection(prepare_traversal(field), *paths, density)
                        np.testing.assert_array_equal(projected.numpy(), rays)
                        field = compact_material(field)
                    original.rows.fill_(0)
                    self.assertEqual(field.rows.numpy()[-2], 3)

    def test_self_difference_releases_every_override(self):
        for device in wp.get_devices():
            points = wp.array([[0, 0, 0], [-4096, 0, 0]], wp.vec3i, device=device)
            entries = wp.array([[1, 1], [1, 1]], wp.vec2i, device=device)
            empty = (wp.empty(0, wp.vec3i, device=device), wp.empty(0, wp.vec2i, device=device))
            leaves = sv.build_blocks(points, "hash")
            source = mat.tiled_material(
                ((points, entries), empty, empty), leaves, wp.zeros(1024, int, device=device), 2
            )
            blank = compact_material(combine_material_masks(source, source, "difference"))
            self.assertEqual(len(blank.rows), 0)
            self.assertEqual(
                [getattr(blank, name).grid.active_count for name in ("root_tiles", "upper_tiles", "lower_tiles")],
                [0, 0, 0],
            )
            np.testing.assert_array_equal(mat.material_weights(blank).numpy(), [0, 0])
