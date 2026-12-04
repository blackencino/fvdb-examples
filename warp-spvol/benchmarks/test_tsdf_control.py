# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Optional CUDA control for the resident portion of fVDB's TSDF fusion."""

import importlib
import importlib.util
import unittest

import numpy as np
import warp as wp

from . import benchmark_tsdf


class TestNativeTSDF(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("fvdb") and wp.is_cuda_available(), "requires fVDB and CUDA")
    def test_weighted_view(self):
        fvdb = importlib.import_module("fvdb")
        torch = importlib.import_module("torch")
        case = benchmark_tsdf.ResidentTSDF()
        case.setup("tree", "cuda:0")
        points = torch.tensor(case.points, dtype=torch.int32, device="cuda:0").contiguous()
        origin = case.voxel_to_camera[:3, 3].tolist()
        grid = fvdb.Grid.from_ijk(points, voxel_size=case.voxel_size, origin=origin)
        pose = torch.eye(4, dtype=torch.float32, device="cuda:0")[None]
        projection = torch.tensor(case.intrinsics, dtype=torch.float32, device="cuda:0")[None]
        result, tsdf, weights = grid.integrate_tsdf(
            case.truncation,
            projection,
            pose,
            wp.to_torch(case.values),
            wp.to_torch(case.weights),
            wp.to_torch(case.depth)[None],
            wp.to_torch(case.confidence)[None],
        )
        # This domain contains the entire dilated set of unprojected pixels.
        self.assertEqual(result.num_voxels, len(points))
        ranks = result.ijk_to_index(points)
        self.assertTrue((ranks >= 0).all().item())
        values, count = case.integrate()
        np.testing.assert_allclose(tsdf.reshape(-1)[ranks].cpu().numpy(), values.numpy(), rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(weights.reshape(-1)[ranks].cpu().numpy(), count.numpy())
