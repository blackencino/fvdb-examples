# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import unittest

import numpy as np
import warp as wp

import warp_spvol as sv

from . import benchmark_indexed_tensor as bench


@unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires the native fVDB operators")
class TestNativeIndexedTensor(unittest.TestCase):
    def test_external_tensor_and_background_adjoint(self):
        fvdb = importlib.import_module("fvdb")
        torch = importlib.import_module("torch")
        for dev in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=dev, layout=layout):
                    case = bench.IndexedTensorSampling()
                    case.setup(layout, dev.alias)
                    native = fvdb.Grid.from_ijk(wp.to_torch(sv.active_voxels(case.grid)).contiguous(), origin=0.0)
                    rows = bench._rows(native.ijk.cpu().numpy())
                    indices = torch.tensor(case.indices.numpy(), dtype=torch.long, device=dev.alias)
                    tensor = torch.tensor(case.table, dtype=torch.float32, device=dev.alias, requires_grad=True)
                    palette = tensor[tuple(indices.T)]
                    exterior = palette[127]
                    data = palette[torch.tensor(rows, device=dev.alias, dtype=torch.long)] - exterior
                    points = torch.tensor(case.positions, device=dev.alias, requires_grad=True)
                    native_values, jacobian = native.sample_trilinear_with_grad(points, data[:, None].contiguous())
                    raw = native_values.reshape(-1) + exterior
                    raw.backward(wp.to_torch(case.seed))
                    np.testing.assert_allclose(raw.detach().cpu().numpy(), case.out.numpy(), atol=4e-7, rtol=0)
                    np.testing.assert_allclose(
                        tensor.grad.cpu().numpy(), case.tensor.grad.numpy(), atol=7e-4, rtol=1e-5
                    )
                    np.testing.assert_allclose(
                        jacobian.detach().cpu().numpy()[:, 0, :] * case.seed.numpy()[:, None],
                        case.points.grad.numpy(),
                        atol=2e-8,
                        rtol=1e-5,
                    )
