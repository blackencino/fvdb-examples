# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time clipped XYZC transfers against fVDB on the same voxel set and feature data."""

import importlib
import os

import numpy as np
import warp as wp

from warp_spvol import (
    active_voxels,
    build_from_voxels,
    inject_from_dense,
    inject_from_voxels,
    inject_to_dense,
    voxel_source_indices,
)


class DenseTransfer:
    params = (["tree", "hash", "fvdb"], [1, 16])
    param_names = ["implementation", "channels"]

    def setup(self, implementation, channels):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        self.native = implementation == "fvdb"
        self.origin = (-14, -15, -11)
        self.shape = (32, 30, 25)
        xyz = np.indices((40, 40, 40), dtype=np.int32).reshape(3, -1).T - 20
        r2 = (xyz**2).sum(axis=1)
        points = np.ascontiguousarray(xyz[(14**2 <= r2) & (r2 < 18**2)])
        dense = np.random.default_rng(2026).normal(size=(*self.shape, channels)).astype(np.float32)
        if self.native:
            try:
                fvdb = importlib.import_module("fvdb")
            except ModuleNotFoundError as error:
                if error.name != "fvdb":
                    raise
                raise NotImplementedError("install fVDB to run the native transfer control") from error
            torch = importlib.import_module("torch")
            self.grid = fvdb.Grid.from_ijk(torch.as_tensor(points, device=str(self.device)))
            coords = self.grid.ijk.cpu().numpy()
            self.dense = torch.as_tensor(dense, device=str(self.device))[None]
        else:
            self.grid = build_from_voxels(wp.array(points, wp.vec3i, device=self.device), implementation)
            coords = active_voxels(self.grid).numpy()
            self.dense = wp.array(dense, float, device=self.device)
        features = (coords @ [0.25, 0.5, 1.0])[:, None] + np.arange(channels) / 16
        features = features.astype(np.float32)
        if self.native:
            self.features = torch.as_tensor(features, device=str(self.device))
        else:
            self.features = wp.array(features, float, device=self.device)
        # The native API leaves duplicate-write order unspecified. Use unique source coordinates
        # for its timing control, with both missing inputs and untouched active destinations.
        samples = np.concatenate((points[::3], points[::20] + 70))
        np.random.default_rng(178).shuffle(samples)
        data = (np.arange(len(samples))[:, None] + np.arange(channels)[None, :] * 0.25).astype(np.float32)
        self.samples = (
            torch.as_tensor(samples, device=str(self.device))
            if self.native
            else wp.array(samples, wp.vec3i, device=self.device)
        )
        self.sample_data = (
            torch.as_tensor(data, device=str(self.device)) if self.native else wp.array(data, float, device=self.device)
        )
        by_coord = {tuple(p): i for i, p in enumerate(samples)}
        inverse = np.array([by_coord.get(tuple(p), -1) for p in coords])
        expected = np.full((len(coords), channels), -2, dtype=np.float32)
        expected[inverse >= 0] = data[inverse[inverse >= 0]]
        source_ids = self.source_indices()
        assigned = self.from_voxels()
        if self.native:
            source_ids, assigned = source_ids.cpu(), assigned.cpu()
        np.testing.assert_array_equal(source_ids.numpy(), inverse)
        np.testing.assert_array_equal(assigned.numpy(), expected)
        local = coords - self.origin
        valid = ((local >= 0) & (local < self.shape)).all(axis=1)
        index = tuple(local[valid].T)
        expected_dense = np.zeros_like(dense)
        expected_dense[index] = features[valid]
        expected_rows = np.zeros_like(features)
        expected_rows[valid] = dense[index]
        observed_dense, observed_rows = self.to_dense(), self.from_dense()
        if self.native:
            observed_dense, observed_rows = observed_dense[0].cpu(), observed_rows.cpu()
        np.testing.assert_array_equal(observed_dense.numpy(), expected_dense)
        np.testing.assert_array_equal(observed_rows.numpy(), expected_rows)

    def from_dense(self):
        if self.native:
            return self.grid.inject_from_dense_cminor(self.dense, self.origin)
        return inject_from_dense(self.grid, self.dense, origin=self.origin)

    def to_dense(self):
        if self.native:
            return self.grid.inject_to_dense_cminor(self.features, self.origin, self.shape)
        return inject_to_dense(self.grid, self.features, self.shape, origin=self.origin)

    def time_from_dense(self, implementation, channels):
        self.from_dense()
        wp.synchronize_device(self.device)

    def time_to_dense(self, implementation, channels):
        self.to_dense()
        wp.synchronize_device(self.device)

    def source_indices(self):
        if self.native:
            return self.grid.ijk_to_inv_index(self.samples)
        return voxel_source_indices(self.grid, self.samples)

    def from_voxels(self):
        if self.native:
            return self.grid.inject_from_ijk(self.samples, self.sample_data, default_value=-2)
        return inject_from_voxels(self.grid, self.samples, self.sample_data, default_value=-2)

    def time_source_indices(self, implementation, channels):
        self.source_indices()
        wp.synchronize_device(self.device)

    def time_from_voxels(self, implementation, channels):
        self.from_voxels()
        wp.synchronize_device(self.device)
