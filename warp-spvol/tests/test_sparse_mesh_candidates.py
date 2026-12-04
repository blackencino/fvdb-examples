# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _sample(field: sv.DistanceIndexGrid, points: wp.array[wp.vec3i], rows: wp.array[wp.int64], values: wp.array[float]):
    i = wp.tid()
    rows[i] = sv.distance_index(field, points[i])
    values[i] = sv.read_distance(field, points[i])


class TestSparseMeshCandidates(unittest.TestCase):
    def test_translated_components_match_compact_field(self):
        base = np.array([[-2, -2, 0.5], [5, -2, 0.5], [-2, 5, 0.5]], np.float32)
        for device in wp.get_devices():
            for layout in ("hash", "tree"):
                reference = sv.mesh_to_udf(
                    wp.array(base, wp.vec3, device=device),
                    wp.array([[0, 1, 2]], wp.vec3i, device=device),
                    2,
                    layout=layout,
                )
                coords, masks = reference.leaf_coords.numpy(), reference.masks.numpy()
                local = reference.values.numpy().ravel()[1 : reference.active_count + 1]
                for gap in (512, 2**22):
                    with self.subTest(device=device, layout=layout, gap=gap):
                        # Two equal faces on the negative component have different vertices.
                        # Shuffle face order to test global lexicographic output and first-face ties.
                        xyz = np.concatenate([base - gap, base - gap, base, base + gap])
                        tri = wp.array([[9, 10, 11], [3, 4, 5], [6, 7, 8], [0, 1, 2]], wp.vec3i, device=device)
                        vertices = wp.array(xyz, wp.vec3, device=device, requires_grad=True)
                        q = wp.array([[-gap] * 3, [0] * 3, [gap] * 3, [gap // 2] * 3], wp.vec3i, device=device)
                        rows = wp.empty(4, wp.int64, device=device)
                        out = wp.empty(4, float, device=device, requires_grad=True)
                        with wp.Tape() as tape:
                            field = sv.mesh_to_udf(vertices, tri, 2, layout=layout)
                            wp.launch(_sample, 4, [field, q], [rows, out], device=device)
                        np.testing.assert_array_equal(
                            field.leaf_coords.numpy(), np.concatenate([coords - gap // 8, coords, coords + gap // 8])
                        )
                        np.testing.assert_array_equal(field.masks.numpy(), np.tile(masks, 3))
                        np.testing.assert_allclose(
                            field.values.numpy().ravel()[1 : field.active_count + 1], np.tile(local, 3), atol=2e-6
                        )
                        np.testing.assert_array_equal(out.numpy(), [0.5, 0.5, 0.5, 2])
                        self.assertEqual(rows.numpy()[-1], 0)
                        np.testing.assert_array_equal(np.diff(rows.numpy()[:3]), reference.active_count)
                        tape.backward(grads={out: wp.array([1, 0, 0, 0], float, device=device)})
                        grad = np.zeros_like(xyz)
                        grad[3:6, 2] = np.array([3, 2, 2]) / 7
                        np.testing.assert_allclose(vertices.grad.numpy(), grad, atol=2e-6)

    def test_triangle_box_capacity_before_sort(self):
        # One huge local AABB, then two AABBs that fit individually and overflow in sum.
        for scale, copies in ((7e6, 1), (6600, 2)):
            xyz = [[0, 0, 0], [scale, scale, 0], [0, 0, scale], [100000, 100000, 100000]]
            for device in wp.get_devices():
                v = wp.array(xyz, wp.vec3, device=device)
                f = wp.array([[0, 1, 2]] * copies + [[3, 3, 3]], wp.vec3i, device=device)
                with patch("warp_spvol._src.voxelize._sorted_candidates", side_effect=AssertionError("oversized sort")):
                    with self.assertRaisesRegex(ValueError, "sort capacity"):
                        sv.mesh_to_udf(v, f, 1)
