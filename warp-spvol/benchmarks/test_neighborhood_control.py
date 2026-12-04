# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Compare batched resident neighborhoods against the fVDB single-grid method."""

import importlib
import importlib.util
import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


@unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires fVDB")
class TestNativeNeighborhood(unittest.TestCase):
    def test_shifted_and_missing_queries(self):
        fvdb = importlib.import_module("fvdb")
        torch = importlib.import_module("torch")

        rng = np.random.default_rng(608)
        ijk = rng.integers(-15, 15, size=(8192, 3), dtype=np.int32)
        q = rng.integers(-12, 12, size=(256, 3), dtype=np.int32)
        for device in wp.get_devices():
            dev = str(device)
            src = torch.as_tensor(ijk, device=dev)
            native = fvdb.Grid.from_ijk(src)
            queries = torch.as_tensor(q, device=dev)
            for extent, shift in ((0, 0), (1, 1), (2, 2)):
                expected = native.neighbor_indexes(queries, extent, shift).reshape(len(q), -1).cpu().numpy()
                for layout in ("tree", "hash"):
                    grid = sv.build_from_voxels(wp.array(ijk, wp.vec3i, device=dev), layout)
                    coords = sv.active_voxels(grid).numpy()
                    remap = native.ijk_to_index(torch.as_tensor(coords, device=dev)).cpu().numpy()
                    ranks = sv.neighbor_ranks(
                        grid, wp.array(q, wp.vec3i, device=device), 2 * extent + 1, stride=2**shift
                    )
                    actual = ranks.numpy()
                    present = actual >= 0
                    np.testing.assert_array_equal(present, expected >= 0)
                    np.testing.assert_array_equal(remap[actual[present]], expected[present])
