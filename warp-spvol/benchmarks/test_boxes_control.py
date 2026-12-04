# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Check rounded box endpoints against fVDB's resident grid queries."""

import importlib
import importlib.util
import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


@unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires fVDB")
class TestNativeBoxes(unittest.TestCase):
    def test_anisotropic_world_boxes(self):
        fvdb = importlib.import_module("fvdb")
        spacing = np.array([0.125, 0.5, 2.0])
        origin = np.array([-1.25, 4.75, 6.0])
        sites = np.indices((23, 17, 19), dtype=np.int32).reshape(3, -1).T - [11, 8, 9]
        sites = sites[((sites[:, 0] * sites[:, 0] + sites[:, 2] * sites[:, 2]) <= 80) & ((sites.sum(axis=1) % 7) != 2)]
        rng = np.random.default_rng(907)
        centers = rng.integers((-30, -24, -30), (30, 24, 30), size=(1200, 3)).astype(np.float64) * 0.5
        for device in wp.get_devices():
            p = wp.array(sites, wp.vec3i, device=device)
            index = wp.array(centers, wp.vec3d, device=device)
            world = wp.array(centers * spacing + origin, wp.vec3d, device=device)
            wp.synchronize_device(device)
            grid = fvdb.Grid.from_ijk(wp.to_torch(p), voxel_size=spacing.tolist(), origin=origin.tolist())
            native_centers = wp.to_torch(world)
            layouts = [sv.build_from_voxels(p, layout=layout) for layout in ("tree", "hash")]
            for lower, upper in (
                ((0, 0, 0), (0, 0, 0)),
                ((-0.5, -1.0, -2.0), (1.5, 1.0, 0.5)),
                ((-2.25, 0, -1.5), (-1.25, 1.0, 0)),
            ):
                args = ((spacing * lower).tolist(), (spacing * upper).tolist())
                for mode, query in (("any", grid.cubes_intersect_grid), ("all", grid.cubes_in_grid)):
                    ref = query(native_centers, *args).cpu().numpy()
                    for g in layouts:
                        got = sv.query_boxes(g, index, lower, upper, mode=mode).numpy()
                        np.testing.assert_array_equal(got, ref)
