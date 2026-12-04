# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Optional numerical comparison with the resident fVDB gather-scatter backend."""

import importlib
import importlib.util
import unittest

import numpy as np
import warp as wp

from . import benchmark_convolution


class TestNativeConvolution(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires fVDB")
    def test_forward_and_adjoint(self):
        torch = importlib.import_module("torch")
        channels = 16
        native = benchmark_convolution.SparseConvolution()
        native.setup("fvdb", channels)
        native.features.requires_grad_()
        native.weights.requires_grad_()
        reference = native.execute()
        seed = np.random.default_rng(660).normal(size=reference.shape).astype(np.float32)
        cotangent = torch.as_tensor(seed[native.order], device=str(native.device))
        dx, dw = torch.autograd.grad(reference, (native.features, native.weights), cotangent)
        native_ranks = np.argsort(native.order)
        dw = dw.permute(2, 3, 4, 1, 0).reshape(27, channels, channels).cpu().numpy()
        for layout in ("tree", "hash"):
            with self.subTest(layout=layout):
                case = benchmark_convolution.SparseConvolution()
                case.setup(layout, channels)
                case.features.requires_grad = case.weights.requires_grad = True
                with wp.Tape() as tape:
                    output = case.execute()
                tape.backward(grads={output: wp.array(seed[case.order], float, device=case.device)})
                rows = native_ranks[case.order]
                np.testing.assert_allclose(output.numpy(), reference.detach().cpu().numpy()[rows], atol=2e-3, rtol=2e-3)
                np.testing.assert_allclose(case.features.grad.numpy(), dx.cpu().numpy()[rows], atol=2e-3, rtol=2e-3)
                np.testing.assert_allclose(case.weights.grad.numpy(), dw, atol=1e-3, rtol=3e-4)
