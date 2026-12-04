# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Prepare and reuse a 3x3x3 submanifold cross-correlation on a shell."""

import importlib
import itertools
import os

import numpy as np
import warp as wp

from warp_spvol import active_voxels, build_from_voxels, convolution_stencil, sparse_convolution


class SparseConvolution:
    params = (["tree", "hash", "fvdb", "fvdb-pred-gather"], [16, 32, 64], [10, 32])
    param_names = ["implementation", "channels", "radius"]

    def setup(self, implementation, channels, radius=10):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        self.native = implementation.startswith("fvdb")
        self.backend = "pred_gather_igemm" if implementation == "fvdb-pred-gather" else "default"
        if self.backend == "pred_gather_igemm" and (not self.device.is_cuda or channels % 32):
            raise NotImplementedError("the fVDB predicate-gather kernel requires CUDA and 32-channel blocks")
        side = 2 * radius + 3
        xyz = np.indices((side, side, side), dtype=np.int32).reshape(3, -1).T - side // 2
        r2 = (xyz**2).sum(axis=1)
        points = np.ascontiguousarray(xyz[((radius - 1) ** 2 <= r2) & (r2 <= (radius + 1) ** 2)])
        points_to_rank = {tuple(p): i for i, p in enumerate(points)}
        rng = np.random.default_rng(755)
        features = rng.standard_normal((len(points), channels), dtype=np.float32)
        weights = rng.standard_normal((27, channels, channels), dtype=np.float32) / np.sqrt(np.float32(27 * channels))
        self.channels = channels
        if self.native:
            try:
                self.fvdb = importlib.import_module("fvdb")
            except ModuleNotFoundError as error:
                if error.name != "fvdb":
                    raise
                raise NotImplementedError("install fVDB for its convolution benchmark") from error
            torch = importlib.import_module("torch")
            self.grid = self.fvdb.GridBatch.from_ijk(
                self.fvdb.JaggedTensor(torch.as_tensor(points, device=str(self.device)))
            )
            coords = self.grid.ijk.jdata.cpu().numpy()
            # fVDB accepts (Cout, Cin, Kx, Ky, Kz), with Kz-major physical storage in its nn layer.
            w = weights.reshape(3, 3, 3, channels, channels).transpose(2, 1, 0, 3, 4).copy()
            self.weights = torch.as_tensor(w, device=str(self.device)).permute(4, 3, 2, 1, 0)
        else:
            self.grid = build_from_voxels(wp.array(points, wp.vec3i, device=self.device), implementation)
            coords = active_voxels(self.grid).numpy()
            self.weights = wp.array(weights, float, device=self.device)
        self.order = np.asarray([points_to_rank[tuple(p)] for p in coords])
        self.features = (
            torch.as_tensor(features[self.order], device=str(self.device))
            if self.native
            else wp.array(features[self.order], float, device=self.device)
        )
        if self.native:
            self.train_features = self.features.detach().requires_grad_()
            self.train_weights = self.weights.detach().requires_grad_()
            self.seed = torch.ones_like(self.features)
        else:
            self.train_features = wp.clone(self.features, requires_grad=True)
            self.train_weights = wp.clone(self.weights, requires_grad=True)
            self.seed = wp.ones_like(self.features)
        self.stencil = self.prepare()
        result = self.execute()
        actual = result.detach().cpu().numpy() if self.native else result.numpy()
        # A direct sum in coordinate space checks the tap orientation on a sampled subset.
        for row in np.linspace(0, len(points) - 1, 32, dtype=int):
            expected = np.zeros(channels, dtype=np.float64)
            for k, offset in enumerate(itertools.product((-1, 0, 1), repeat=3)):
                j = points_to_rank.get(tuple(coords[row] + offset))
                if j is not None:
                    expected += features[j].astype(np.float64) @ weights[k]
            np.testing.assert_allclose(actual[row], expected, atol=2e-3, rtol=2e-3)

    def prepare(self):
        if self.native:
            return self.fvdb.ConvolutionPlan.from_grid_batch(
                3,
                1,
                self.grid,
                self.grid,
                channel_pairs=((self.channels, self.channels),),
                expert_config={"backend": self.backend},
            )
        return convolution_stencil(self.grid)

    def execute(self):
        if self.native:
            return self.stencil.execute(self.features, self.weights)
        return sparse_convolution(self.stencil, self.features, self.weights)

    def time_prepare(self, implementation, channels, radius):
        self.prepare()
        wp.synchronize_device(self.device)

    def time_execute(self, implementation, channels, radius):
        self.execute()
        wp.synchronize_device(self.device)

    def time_forward_backward(self, implementation, channels, radius):
        if self.native:
            result = self.stencil.execute(self.train_features, self.train_weights)
            importlib.import_module("torch").autograd.grad(result, (self.train_features, self.train_weights), self.seed)
        else:
            self.train_features.grad.zero_()
            self.train_weights.grad.zero_()
            with wp.Tape() as tape:
                result = sparse_convolution(self.stencil, self.train_features, self.train_weights)
            tape.backward(grads={result: self.seed})
        wp.synchronize_device(self.device)
