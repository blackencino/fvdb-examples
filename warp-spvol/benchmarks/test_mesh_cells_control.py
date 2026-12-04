# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Measure conservative cell coverage relative to the fVDB sampled triangle topology."""

import importlib
import importlib.util
import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


class TestNativeMeshCells(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires fVDB")
    def test_sampled_surface_is_covered(self):
        torch = importlib.import_module("torch")
        fvdb = importlib.import_module("fvdb")
        v = np.array(
            [[-2.25, -1.75, -0.875], [7.125, 1.125, 3.0625], [1.25, 4.0625, -2.125]],
            dtype=np.float32,
        )
        tri = np.array([[0, 1, 2]], np.int32)
        for device in wp.get_devices():
            grid = sv.mesh_to_grid(wp.array(v, wp.vec3, device=device), wp.array(tri, wp.vec3i, device=device))
            native = fvdb.Grid.from_mesh(
                torch.as_tensor(v, device=str(device)), torch.as_tensor(tri, device=str(device))
            )
            conservative = set(map(tuple, sv.active_voxels(grid).numpy()))
            sampled = set(map(tuple, native.ijk.cpu().numpy()))
            self.assertTrue(sampled)
            # Native rounds regularly spaced surface samples. Cells touched only
            # by a sliver between those samples can be absent from its topology.
            self.assertLess(sampled, conservative)
