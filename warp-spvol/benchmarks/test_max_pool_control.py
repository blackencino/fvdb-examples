# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Compare max-pooling adjoints with fVDB on a shell with exact channel ties."""

import importlib
import importlib.util
import unittest

import numpy as np
import warp as wp

import warp_spvol as sv

from . import benchmark_resampling


class TestNativeMaxPool(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires fVDB")
    def test_channel_winners(self):
        torch = importlib.import_module("torch")
        native = benchmark_resampling.GridResampling()
        native.setup("fvdb")
        data = torch.cat((native.fine_data, torch.ones_like(native.fine_data), -native.fine_data), dim=1)
        native.fine_data = data.requires_grad_()
        expected = native._max_pool()
        seed = torch.arange(expected.numel(), device=str(native.device), dtype=torch.float32).reshape(expected.shape)
        gradient = torch.autograd.grad(expected, data, seed)[0]
        for layout in ("tree", "hash"):
            with self.subTest(layout=layout):
                case = benchmark_resampling.GridResampling()
                case.setup(layout)
                fp = sv.active_voxels(case.fine)
                cp = sv.active_voxels(case.coarse)
                wp.synchronize_device(case.device)
                fine = native.fine.ijk_to_index(wp.to_torch(fp))
                coarse = native.coarse.ijk_to_index(wp.to_torch(cp))
                case.fine_data = wp.array(data[fine].detach().cpu().numpy(), device=case.device, requires_grad=True)
                with wp.Tape() as tape:
                    y = case._max_pool()
                tape.backward(grads={y: wp.array(seed[coarse].cpu().numpy(), device=case.device)})
                np.testing.assert_array_equal(y.numpy(), expected[coarse].detach().cpu().numpy())
                np.testing.assert_array_equal(case.fine_data.grad.numpy(), gradient[fine].cpu().numpy())

    @unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires fVDB")
    def test_strided_windows(self):
        torch = importlib.import_module("torch")
        native = benchmark_resampling.GridResampling()
        native.setup("fvdb")
        native.fine_data.requires_grad_()
        for layout in ("tree", "hash"):
            case = benchmark_resampling.GridResampling()
            case.setup(layout)
            wp.synchronize_device(case.device)
            fine = native.fine.ijk_to_index(wp.to_torch(sv.active_voxels(case.fine)))
            coarse = native.coarse.ijk_to_index(wp.to_torch(sv.active_voxels(case.coarse)))
            case.fine_data = wp.array(
                native.fine_data[fine].detach().cpu().numpy(), device=case.device, requires_grad=True
            )
            for stride in ((2, 2, 1), (4, 3, 2)):
                for name in ("_pool", "_max_pool"):
                    extent = (4, 3, 2)
                    expected = getattr(native, name)(extent, stride)
                    with wp.Tape() as tape:
                        value = getattr(case, name)(extent, stride)
                    np.testing.assert_allclose(value.numpy(), expected[coarse].detach().cpu().numpy(), atol=2e-6)
                    if stride == extent:
                        # Native v0.6 writes one adjoint per fine voxel; nonoverlap makes each owner unique.
                        seed = (
                            torch.arange(expected.numel(), device=str(native.device), dtype=torch.float32).reshape(
                                expected.shape
                            )
                            % 17
                        )
                        grad = torch.autograd.grad(expected, native.fine_data, seed)[0]
                        tape.backward(grads={value: wp.array(seed[coarse].cpu().numpy(), device=case.device)})
                        np.testing.assert_allclose(case.fine_data.grad.numpy(), grad[fine].cpu().numpy(), atol=2e-6)
                        tape.zero()
