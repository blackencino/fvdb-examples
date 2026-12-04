# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Optional fVDB control for rank-resolved topology and transformed wireframes."""

import importlib
import importlib.util
import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


@unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires fVDB")
class TestNativeDual(unittest.TestCase):
    def test_geometry_in_anisotropic_world_space(self):
        fvdb = importlib.import_module("fvdb")
        spacing = np.array([0.125, 0.25, 0.5])
        origin = np.array([1.75, -0.625, 7.25])
        block = np.indices((4, 3, 3), dtype=np.int32).reshape(3, -1).T
        coords = np.concatenate([block + np.array([4094, -9, -1]), block - [9, 8, 7], [[0, 0, 0]]])
        for device in wp.get_devices():
            pts = wp.array(coords, wp.vec3i, device=device)
            wp.synchronize_device(device)
            native = fvdb.Grid.from_ijk(wp.to_torch(pts), voxel_size=spacing.tolist(), origin=origin.tolist())
            for layout in ("tree", "hash"):
                g = sv.build_from_voxels(pts, layout)
                for interior in (False, True):
                    d = sv.dual_grid(g, exclude_border=interior)
                    labels = sv.active_voxels(d)
                    reference = native.dual_grid(exclude_border=interior)
                    self.assertEqual(d.active_count, reference.num_voxels)
                    # Native uses the lower-center label for a fully occupied corner.
                    wp.synchronize_device(device)
                    ijk = wp.to_torch(labels) - int(interior)
                    ids = reference.ijk_to_index(ijk).cpu().numpy()
                    np.testing.assert_array_equal(np.sort(ids), np.arange(len(labels)))
                    np.testing.assert_array_equal(reference.origin.cpu().numpy(), origin - spacing / 2)
                verts, edges = sv.edge_network(g)
                native_verts, native_edges = native.edge_network()
                source = sv.active_voxels(g)
                wp.synchronize_device(device)
                native_ids = native.ijk_to_index(wp.to_torch(source)).cpu().numpy()
                expected = native_verts.cpu().numpy().reshape(-1, 8, 3)[native_ids]
                np.testing.assert_array_equal(verts.numpy().reshape(-1, 8, 3) * spacing + origin, expected)
                n = len(native_ids)
                rel = native_edges.cpu().numpy().reshape(n, 12, 2)[native_ids] - 8 * native_ids[:, None, None]
                warp_edges = edges.numpy().reshape(n, 12, 2) - 8 * np.arange(n)[:, None, None]
                for actual, other in zip(warp_edges, rel, strict=True):
                    self.assertEqual(set(map(tuple, np.sort(actual, axis=1))), set(map(tuple, np.sort(other, axis=1))))
