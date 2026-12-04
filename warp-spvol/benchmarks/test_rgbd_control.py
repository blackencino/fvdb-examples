# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Check registered features against fVDB's CUDA integrate_tsdf_with_features."""

import importlib
import importlib.util
import unittest

import numpy as np
import warp as wp

from . import benchmark_rgbd


class TestNativeRGBD(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("fvdb") and wp.is_cuda_available(), "requires fVDB and CUDA")
    def test_rgb_and_learned_features(self):
        fvdb = importlib.import_module("fvdb")
        torch = importlib.import_module("torch")
        for channels, dtype in ((3, wp.uint8), (16, wp.float32)):
            case = benchmark_rgbd.ResidentFeatureTSDF()
            case.setup(channels, "cuda:0")
            base = case.resident
            points = torch.tensor(base.points, dtype=torch.int32, device="cuda:0").contiguous()
            grid = fvdb.Grid.from_ijk(points, voxel_size=base.voxel_size, origin=base.voxel_to_camera[:3, 3].tolist())
            native_features = torch.empty(
                (len(points), channels), device="cuda:0", dtype=torch.uint8 if dtype == wp.uint8 else torch.float32
            )
            if dtype == wp.uint8:
                case.features = wp.array(case.features.numpy(), wp.uint8, device="cuda:0")
                case.image = wp.array(case.image.numpy(), wp.uint8, device="cuda:0")
            native_features[grid.ijk_to_index(points)] = wp.to_torch(case.features)
            native, tsdf, weights, features = grid.integrate_tsdf_with_features(
                base.truncation,
                torch.tensor(base.intrinsics, dtype=torch.float32, device="cuda:0")[None],
                torch.eye(4, device="cuda:0")[None],
                wp.to_torch(base.values),
                native_features,
                wp.to_torch(base.weights),
                wp.to_torch(base.depth)[None],
                wp.to_torch(case.image)[None],
                wp.to_torch(base.confidence)[None],
            )
            self.assertEqual(native.num_voxels, len(points))
            ranks = native.ijk_to_index(points)
            a, w, f = case.integrate()
            np.testing.assert_allclose(tsdf.reshape(-1)[ranks].cpu().numpy(), a.numpy(), rtol=1e-6, atol=1e-7)
            np.testing.assert_array_equal(weights.reshape(-1)[ranks].cpu().numpy(), w.numpy())
            np.testing.assert_allclose(features[ranks].cpu().numpy(), f.numpy(), rtol=1e-6, atol=1e-7)
