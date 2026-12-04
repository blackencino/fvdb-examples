# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


def _reference(xyz):
    indices = {tuple(map(int, p)): i for i, p in enumerate(xyz)}
    labels = np.full(len(xyz), -1, np.int32)
    count = 0
    for site, i in indices.items():
        if labels[i] >= 0:
            continue
        frontier = [site]
        labels[i] = count
        while frontier:
            p = frontier.pop()
            for axis in range(3):
                for sign in (-1, 1):
                    q = list(p)
                    q[axis] += sign
                    j = indices.get(tuple(q))
                    if j is not None and labels[j] < 0:
                        labels[j] = count
                        frontier.append(tuple(q))
        count += 1
    return labels, count


class TestComponents(unittest.TestCase):
    def check_grid(self, grid):
        coords = sv.active_voxels(grid).numpy()
        expected, components = _reference(coords)
        labels, count = sv.connected_components(grid)
        self.assertEqual(count, components)
        self.assertEqual(labels.dtype, wp.int32)
        np.testing.assert_array_equal(labels.numpy(), expected)
        return count

    def test_masks_seams_and_signed_limits(self):
        rng = np.random.default_rng(8143)
        box = np.indices((18, 10, 17)).reshape(3, -1).T - (9, 7, 8)
        boundary = [[x, 2, 0] for x in (-(2**31), -(2**31) + 1, 2**31 - 2, 2**31 - 1)]
        samples = [
            (density, np.vstack((box[rng.random(len(box)) < density], boundary)).astype("i4"))
            for density in (0.08, 0.4, 0.85)
        ]
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                for density, points in samples:
                    with self.subTest(device=device, layout=layout, density=density):
                        grid = sv.build_from_voxels(wp.array(points, wp.vec3i, device=device), layout)
                        self.check_grid(grid)

    def test_face_edge_corner_and_empty(self):
        contacts = [(0, 0, 0), (1, 0, 0), (2, 1, 0), (3, 2, 1)]
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    empty = sv.build_blocks(wp.empty(0, wp.vec3i, device=device), layout)
                    self.assertEqual(self.check_grid(empty), 0)
                    grid = sv.build_from_voxels(wp.array(contacts, wp.vec3i, device=device), layout)
                    self.assertEqual(self.check_grid(grid), 3)
                    blocks = sv.build_blocks(wp.array(contacts, wp.vec3i, device=device), layout)
                    self.assertEqual(self.check_grid(blocks), 3)
