# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np

from warp_spvol.examples.mesh_pipeline import process


class TestMeshPipeline(unittest.TestCase):
    def test_open_offset_in_world_space(self):
        vertices = [[10, 20, 30], [16, 20, 30], [16, 26, 30], [10, 26, 30]]
        v, f = process(vertices, [[0, 1, 2], [0, 2, 3]], unsigned=True, resolution=12)
        self.assertGreater(len(f), 0)
        np.testing.assert_allclose(v.min(0), [9.5, 19.5, 29.5], atol=1e-5)
        np.testing.assert_allclose(v.max(0), [16.5, 26.5, 30.5], atol=1e-5)
