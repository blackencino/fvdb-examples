# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Measure reconstruction from an empty grid over three finite calibrated depth images."""

import importlib
import os

import numpy as np
import warp as wp

import warp_spvol as sv


class DepthGrowth:
    params = ["tree", "hash", "fvdb"]
    param_names = ["implementation"]

    def setup(self, implementation):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        self.native = implementation == "fvdb"
        if self.native:
            if not self.device.is_cuda:
                raise NotImplementedError("fVDB TSDF fusion requires CUDA")
            try:
                fvdb = importlib.import_module("fvdb")
            except ModuleNotFoundError as error:
                if error.name != "fvdb":
                    raise
                raise NotImplementedError("install fVDB for the native control") from error
            torch = importlib.import_module("torch")
        # The narrow-frustum views keep all observed voxels away from the
        # (-1,0) screen strip, where fVDB's integer cast and floor differ.
        poses = [
            (0.0, 33.23, 35.52, 7.753, 2.431, -0.0732, -0.0975),
            (0.53, 51.35, 50.61, 1.681, 4.590, 0.2870, -0.1294),
            (-0.45, 52.23, 48.70, 0.518, 2.415, -0.2450, 0.0874),
        ]
        spacing = np.array([0.35, 0.29, 0.375])
        self.frames = []
        y, x = np.indices((6, 9))
        d = (2.2 + 0.1 * np.sin(x + 0.3 * y) + 0.09 * y).astype(np.float32)
        confidence = (0.5 + (x + 2 * y) % 5 * 0.25).astype(np.float32)
        observed = {}
        for angle, fx, fy, cx, cy, tx, ty in poses:
            c, s = np.cos(angle), np.sin(angle)
            pose = np.eye(4)
            pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
            pose[:3, 3] = [tx, ty, 2.3]
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
            transform = pose @ np.diag([*spacing, 1.0])
            points = (np.dstack((x, y, np.ones_like(x))) @ np.linalg.inv(K).T * d[:, :, None]).reshape(-1, 3)
            centers = np.floor((points - pose[:3, 3]) @ pose[:3, :3] / spacing + 0.5).astype(int)
            delta = np.indices((3,) * 3).reshape(3, -1).T - 1
            seed = np.unique((centers[:, None] + delta).reshape(-1, 3), axis=0)
            for p in seed:
                observed.setdefault(tuple(p), (0.0, 0.0))
            for xyz, (v, w) in list(observed.items()):
                q = (transform @ [*xyz, 1.0])[:3]
                uv = (K @ q)[:2] / q[2]
                if q[2] > 0 and np.all(uv >= 0) and np.all(uv < [d.shape[1], d.shape[0]]):
                    col, row = np.floor(uv).astype(int)
                    gap = d[row, col] - q[2]
                    if gap > -0.25:
                        weight = confidence[row, col]
                        observed[xyz] = (np.float32((v * w + weight * min(1.0, gap / 0.25)) / (w + weight)), w + weight)
            if self.native:
                self.frames.append(
                    tuple(
                        torch.as_tensor(a, dtype=torch.float32, device=self.device.alias)[None]
                        for a in (K, np.linalg.inv(pose), d, confidence)
                    )
                )
            else:
                self.frames.append(
                    (transform, K, wp.array(d, device=self.device), wp.array(confidence, device=self.device))
                )
        if self.native:
            self.empty = fvdb.Grid.from_ijk(
                torch.empty((0, 3), dtype=torch.int32, device=self.device.alias), voxel_size=spacing.tolist()
            )
            self.zero = torch.empty(0, dtype=torch.float32, device=self.device.alias)
        else:
            self.empty = sv.build_blocks(wp.empty(0, wp.vec3i, device=self.device), implementation)
            self.zero = wp.empty(0, float, device=self.device)
        g, v, w = self.run()
        xyz = g.ijk.cpu().numpy() if self.native else sv.active_voxels(g).numpy()
        if len(xyz) != len(observed) or set(map(tuple, xyz)) != set(observed):
            raise ValueError("reconstructed support disagrees with unprojected and dilated pixel centers")
        expected = np.array([observed[tuple(p)] for p in xyz])
        v, w = (a.cpu().numpy() if self.native else a.numpy() for a in (v, w))
        np.testing.assert_array_equal(w.reshape(-1), expected[:, 1])
        np.testing.assert_allclose(v.reshape(-1), expected[:, 0], rtol=3e-6, atol=2e-6)
        wp.synchronize_device(self.device)

    def run(self):
        g, v, w = self.empty, self.zero, self.zero
        for first, second, d, confidence in self.frames:
            if self.native:
                g, v, w = g.integrate_tsdf(0.25, first, second, v, w, d, confidence)
            else:
                g, v, w = sv.integrate_depth_map(
                    g, v, w, d, voxel_to_camera=first, intrinsics=second, truncation=0.25, pixel_weights=confidence
                )
        return g, v, w

    def time_reconstruct(self, implementation):
        self.run()
        wp.synchronize_device(self.device)
