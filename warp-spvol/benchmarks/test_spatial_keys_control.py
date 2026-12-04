# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import unittest

import numpy as np

from . import benchmark_spatial_keys


@unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires fVDB's native spatial encoders")
class TestNativeSpatialKeys(unittest.TestCase):
    def test_axis_order_and_curve(self):
        for curve in ("morton", "hilbert"):
            for order in ("xyz", "zyx"):
                native = benchmark_spatial_keys.SpatialKeys()
                native.setup("fvdb", curve, order)
                expected = native.run().cpu().numpy()[native.coordinate_order]
                for layout in ("tree", "hash"):
                    with self.subTest(curve=curve, order=order, layout=layout):
                        case = benchmark_spatial_keys.SpatialKeys()
                        case.setup(layout, curve, order)
                        np.testing.assert_array_equal(case.run().numpy()[case.coordinate_order], expected)
