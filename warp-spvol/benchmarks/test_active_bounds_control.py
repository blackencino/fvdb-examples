# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import unittest

import numpy as np

from . import benchmark_topology


@unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires the native fVDB Grid")
class TestNativeActiveBounds(unittest.TestCase):
    def test_full_and_masked(self):
        for support in ("masked", "full"):
            native = benchmark_topology.ActiveBounds()
            native.setup("fvdb", support)
            expected = native.run().cpu().numpy()
            for layout in ("tree", "hash"):
                with self.subTest(layout=layout, support=support):
                    case = benchmark_topology.ActiveBounds()
                    case.setup(layout, support)
                    np.testing.assert_array_equal(case.run().numpy(), expected)
