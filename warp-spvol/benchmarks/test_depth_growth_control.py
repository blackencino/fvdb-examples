# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Optional native controls for the image-boundary and confidence conventions."""

import importlib
import importlib.util
import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


class TestNativeDepthGrowth(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("fvdb") and wp.is_cuda_available(), "requires fVDB and CUDA")
    def test_pixel_zero_and_fractional_negative_projection(self):
        fvdb = importlib.import_module("fvdb")
        torch = importlib.import_module("torch")
        dev = "cuda:0"
        K = np.eye(3)
        pose = np.eye(4)
        pose[:3, 3] = [-0.25, 0, 1.0]

        def tensor(a):
            return torch.as_tensor(a, dtype=torch.float32, device=dev)

        points = torch.tensor([[0, 0, 0]], dtype=torch.int32, device=dev)
        old = fvdb.Grid.from_ijk(points)
        native_zero = tensor([0.0])
        g = sv.build_from_voxels(wp.zeros(1, wp.vec3i, device=dev), "hash")
        zero = wp.zeros(1, float, device=dev)
        for d, w in ((1.25, 1.0), (20.0, 0.0)):
            native, t, weight = old.integrate_tsdf(
                0.5,
                tensor(K)[None],
                tensor(np.linalg.inv(pose))[None],
                native_zero,
                native_zero,
                tensor([[[d]]]),
                tensor([[[w]]]),
            )
            result, _, weight_warp = sv.integrate_depth_map(
                g,
                zero,
                zero,
                wp.array([[d]], float, device=dev),
                voxel_to_camera=pose,
                intrinsics=K,
                truncation=0.5,
                pixel_weights=wp.array([[w]], float, device=dev),
            )
            if w:
                # Native truncation towards zero accepts u=-0.25 into pixel zero.
                pts = sv.active_voxels(result).numpy()
                self.assertEqual(set(map(tuple, pts)), set(map(tuple, native.ijk.cpu().numpy())))
                rank = native.ijk_to_index(points)
                self.assertEqual(weight.reshape(-1)[rank].item(), 1.0)
                self.assertEqual(t.reshape(-1)[rank].item(), 0.5)
                self.assertEqual(weight_warp.numpy()[np.all(pts == 0, axis=1)].item(), 0.0)
            else:
                # Native unprojects zero-confidence pixels before filtering observations.
                self.assertEqual(result.active_count, 1)
                self.assertEqual(native.num_voxels, 28)
                self.assertEqual(int(torch.count_nonzero(weight)), 0)
