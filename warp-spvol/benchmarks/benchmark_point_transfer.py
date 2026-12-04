# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Time resident nearest-active, linear and Bezier feature transfers on a single grid."""

import importlib
import os

import numpy as np
import warp as wp

import warp_spvol as sv


class PointTransfer:
    params = (["tree", "hash", "fvdb"], ["nearest", "linear", "bezier"])
    param_names = ["implementation", "mode"]

    def setup(self, implementation, mode):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        self.native = implementation == "fvdb"
        xyz = np.indices((24, 16, 16), dtype=np.int32).reshape(3, -1).T - [12, 8, 8]
        xyz = xyz[np.sum(xyz, axis=1) % 5 != 0].astype(np.int32)
        rng = np.random.default_rng(171)
        q = rng.uniform([-14, -9, -9], [14, 9, 9], (8192, 3)).astype(np.float32)
        if mode == "nearest":
            q[:8] = np.arange(-4, 4)[:, None] + np.float32(0.5)
        sources = rng.standard_normal((len(q), 4)).astype(np.float32)
        if self.native:
            try:
                fvdb = importlib.import_module("fvdb")
            except ModuleNotFoundError as error:
                if error.name != "fvdb":
                    raise
                raise NotImplementedError("install fVDB for the native point transfer") from error
            torch = importlib.import_module("torch")

            def matrix(a):
                return torch.as_tensor(a, device=self.device.alias)

            grid = fvdb.Grid.from_ijk(matrix(xyz))
            coords = grid.ijk.cpu().numpy()
            self.sample = {
                "nearest": grid.sample_nearest,
                "linear": grid.sample_trilinear,
                "bezier": grid.sample_bezier,
            }[mode]
            if mode != "nearest":
                self.deposit = grid.splat_trilinear if mode == "linear" else grid.splat_bezier
                self.sample_with_grad = (
                    grid.sample_trilinear_with_grad if mode == "linear" else grid.sample_bezier_with_grad
                )
            self.points = matrix(q)
        else:
            grid = sv.build_from_voxels(wp.array(xyz, wp.vec3i, device=self.device), implementation)
            coords = sv.active_voxels(grid).numpy()

            def matrix(a):
                return wp.array(a, device=self.device)

            self.sample = lambda p, f: sv.sample_features(grid, p, f, mode=mode)
            self.deposit = lambda p, f: sv.deposit_features(grid, p, f, mode=mode)
            self.sample_with_grad = lambda p, f: sv.sample_features_with_grad(grid, p, f, mode=mode)
            self.points = wp.array(q, wp.vec3, device=self.device)
        self.order = np.lexsort(coords.T[::-1])
        self.field = matrix(np.column_stack((coords / 8, np.sin(coords[:, 0]))).astype(np.float32))
        self.particles = matrix(sources)
        wp.synchronize_device(self.device)

    def time_sample(self, implementation, mode):
        self.sample(self.points, self.field)
        wp.synchronize_device(self.device)

    def time_sample_with_grad(self, implementation, mode):
        self.sample_with_grad(self.points, self.field)
        wp.synchronize_device(self.device)

    time_sample_with_grad.skip_params = [("fvdb", "nearest")]

    def time_deposit(self, implementation, mode):
        self.deposit(self.points, self.particles)
        wp.synchronize_device(self.device)

    # fVDB exposes the nearest transpose through autograd only.
    time_deposit.skip_params = [("fvdb", "nearest")]
