# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Optional fVDB controls for resident box construction and dense feature transfer."""

import importlib
import importlib.util
import unittest

import numpy as np
import warp as wp

from warp_spvol import active_voxels, build_box

from . import benchmark_dense


class TestNativeDenseTransfer(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires fVDB")
    def test_forward_and_adjoint(self):
        torch = importlib.import_module("torch")
        channels = 3
        native = benchmark_dense.DenseTransfer()
        native.setup("fvdb", channels)
        native.dense.requires_grad_()
        native.features.requires_grad_()
        for layout in ("tree", "hash"):
            with self.subTest(layout=layout):
                case = benchmark_dense.DenseTransfer()
                case.setup(layout, channels)
                case.dense.requires_grad = case.features.requires_grad = True
                coords = active_voxels(case.grid).numpy()
                ranks = native.grid.ijk_to_index(torch.as_tensor(coords, device=str(native.device)).contiguous())
                native_rows, native_dense = native.from_dense(), native.to_dense()
                seed_dense = np.random.default_rng(819).normal(size=native_dense.shape).astype(np.float32)
                seed_rows = np.random.default_rng(924).normal(size=native_rows.shape).astype(np.float32)
                d_image = torch.autograd.grad(
                    native_rows, native.dense, torch.as_tensor(seed_rows, device=str(native.device))
                )[0]
                d_rows = torch.autograd.grad(
                    native_dense, native.features, torch.as_tensor(seed_dense, device=str(native.device))
                )[0]
                with wp.Tape() as tape:
                    rows, dense = case.from_dense(), case.to_dense()
                tape.backward(
                    grads={
                        rows: wp.array(seed_rows[ranks.cpu().numpy()], float, device=case.device),
                        dense: wp.array(seed_dense[0], float, device=case.device),
                    }
                )
                np.testing.assert_array_equal(rows.numpy(), native_rows[ranks].detach().cpu().numpy())
                np.testing.assert_array_equal(dense.numpy(), native_dense[0].detach().cpu().numpy())
                np.testing.assert_array_equal(case.features.grad.numpy(), d_rows[ranks].cpu().numpy())
                np.testing.assert_array_equal(case.dense.grad.numpy(), d_image[0].cpu().numpy())


class TestNativeBox(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires fVDB")
    def test_regular_and_masked_construction(self):
        fvdb = importlib.import_module("fvdb")
        torch = importlib.import_module("torch")
        dims = (18, 7, 23)
        x, y, z = np.indices(dims)
        inside = (x - 5) ** 2 + 3 * (y - 2) ** 2 + (z - 11) ** 2 < 31
        for device in wp.get_devices():
            for origin in ((-11, 2, -16), (2**31 - dims[0], -(2**31), 8)):
                hi = tuple(a + n - 1 for a, n in zip(origin, dims, strict=True))
                for masked in (False, True):
                    native_mask = torch.as_tensor(inside, device=str(device)) if masked else None
                    native = fvdb.Grid.from_dense(dims, ijk_min=origin, mask=native_mask, device=str(device))
                    coords = native.ijk.cpu().numpy()
                    for layout in ("tree", "hash"):
                        view = wp.array(np.repeat(inside, 2, axis=0), device=device)[::2] if masked else None
                        g = build_box(origin, hi, mask=view, layout=layout, device=device)
                        xyz = active_voxels(g).numpy()
                        remap = native.ijk_to_index(torch.as_tensor(xyz, device=str(device))).cpu().numpy()
                        with self.subTest(device=str(device), origin=origin, layout=layout, masked=masked):
                            np.testing.assert_array_equal(np.sort(remap), np.arange(len(coords)))
                            np.testing.assert_array_equal(coords[remap], xyz)
