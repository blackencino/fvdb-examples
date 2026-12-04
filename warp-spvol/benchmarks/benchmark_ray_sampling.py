# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time uniform sampling on reusable resident ray paths, including interval compaction."""

import importlib
import os
from pathlib import Path

import numpy as np
import warp as wp

import warp_spvol as sv


class UniformRaySamples:
    params = (["cpu", "cuda:0"], [0.25, 2.0], [0.0, 0.125])
    param_names = ["device", "step", "cone_angle"]

    def setup(self, device, step, cone_angle):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        leaves = np.indices((4, 4, 4)).reshape(3, -1).T
        leaves = leaves[leaves[:, 0] != 2]
        grid = sv.build_blocks(wp.array(leaves, wp.vec3i, device=device))
        count = 4096
        yz = np.random.default_rng(861).uniform(0, 32, (count, 2))
        origins = wp.array(np.column_stack([np.full(count, -0.125), yz]), wp.vec3d, device=device)
        directions = wp.full(count, wp.vec3d(1, 0, 0), device=device)
        self.rows = sv.trace_rays(grid, origins, directions, (0, 0, 0), (32, 32, 32))
        offsets, bins = sv.uniform_ray_samples(self.rows, step, cone_angle=cone_angle)
        lengths = np.diff(bins.numpy(), axis=1).reshape(-1)
        np.testing.assert_allclose(np.add.reduceat(lengths, offsets.numpy()[:-1]), 24)

    def time_subdivide(self, device, step, cone_angle):
        sv.uniform_ray_samples(self.rows, step, cone_angle=cone_angle)
        wp.synchronize_device(device)

    def time_midpoint_bins(self, device, step, cone_angle):
        sv.uniform_ray_samples(self.rows, step, t_min=0.1875, cone_angle=cone_angle, mode="midpoint")
        wp.synchronize_device(device)


def _scan_shell(scan):
    root = os.environ.get("SPVOL_STUDY_DATA")
    if not root:
        raise NotImplementedError("set SPVOL_STUDY_DATA to use the archived scans")
    with np.load(Path(root) / "scans" / f"{scan}-256.npz") as data:
        n = int(data["n"])
        leaf, slot = np.nonzero(np.abs(data["values"].reshape(-1, 512)) < 4.0)
        sites = 8 * data["coords"][leaf] + np.column_stack((slot >> 6, (slot >> 3) & 7, slot & 7))
    xy = np.indices((n, n)).reshape(2, -1).T
    origins = np.column_stack((xy + 0.5 - n // 2, np.full(n * n, -0.75 * n - 0.125)))
    return n, sites.astype(np.int32), origins


class ScanConeSamples:
    """Time traversal and sampling of a four-voxel surface band in one orthographic view."""

    params = (["armadillo", "buddha", "bunny", "dragon"], ["tree", "hash", "fvdb"], [0.0, 0.015625])
    param_names = ["scan", "implementation", "cone_angle"]

    def setup(self, scan, implementation, cone_angle):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        n, sites, origins = _scan_shell(scan)
        coords = wp.array(sites, wp.vec3i, device=self.device)
        origins = wp.array(origins, wp.vec3d, device=self.device)
        directions = wp.full(len(origins), wp.vec3d(0, 0, 1), device=self.device)
        if implementation == "fvdb":
            try:
                fvdb = importlib.import_module("fvdb")
            except ModuleNotFoundError as error:
                if error.name != "fvdb":
                    raise
                raise NotImplementedError("install fVDB to run the native sampler") from error
            wp.synchronize_device(self.device)
            grid = fvdb.Grid.from_ijk(wp.to_torch(coords), origin=0.5)
            origins, directions = wp.to_torch(origins), wp.to_torch(directions)
            near = wp.to_torch(wp.zeros(len(origins), wp.float64, device=self.device))
            far = wp.to_torch(wp.full(len(origins), float(2 * n), wp.float64, device=self.device))
            self.query = lambda: grid.uniform_ray_samples(origins, directions, near, far, 0.5, cone_angle)
            result = self.query()
            offsets, bins = result.joffsets.cpu().numpy(), result.jdata.cpu().numpy()
        else:
            grid = sv.build_from_voxels(coords, layout=implementation)

            def query():
                rows = sv.trace_rays(grid, origins, directions, (-n // 2,) * 3, (n // 2,) * 3)
                return sv.uniform_ray_samples(rows, 0.5, t_max=2 * n, cone_angle=cone_angle)

            self.query = query
            offsets, bins = (a.numpy() for a in self.query())
        # Each occupied voxel crossed along +z contributes one unit of ray length.
        # Compare against site projection without constructing any ray intervals.
        rays = np.repeat(np.arange(n * n), np.diff(offsets))
        measured = np.bincount(rays, bins[:, 1] - bins[:, 0], minlength=n * n)
        i, j = sites[:, :2].T + n // 2
        np.testing.assert_allclose(measured, np.bincount(n * i + j, minlength=n * n), atol=2e-6, rtol=0)

    def time_trace_and_sample(self, scan, implementation, cone_angle):
        self.query()
        wp.synchronize_device(self.device)


class FirstActive:
    params = (["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ["layout", "device"]

    def setup(self, layout, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        blocks = np.indices((32, 8, 8), dtype=np.int32).reshape(3, -1).T
        self.grid = sv.build_blocks(wp.array(blocks, wp.vec3i, device=device), layout)
        rng = np.random.default_rng(458)
        origins = rng.uniform(-8, 72, (4096, 3))
        origins[:, 0] = -8
        self.origins = wp.array(origins, wp.vec3d, device=device)
        self.directions = wp.full(len(origins), wp.vec3d(1, 0, 0), device=device)
        self.bounds = ((0, 0, 0), (256, 64, 64))
        expected = np.all((origins[:, 1:] >= 0) & (origins[:, 1:] < 64), axis=1)
        ranks, intervals = self.run()
        np.testing.assert_equal(ranks.numpy() >= 0, expected)
        np.testing.assert_equal(intervals.numpy()[expected, 0], 8)

    def run(self):
        return sv.first_active(self.grid, self.origins, self.directions, *self.bounds)

    def time_first_active(self, layout, device):
        self.run()
        wp.synchronize_device(device)


class RayGeometry:
    """Time differentiable geometry on a saved path and backpropagation into the camera rays."""

    params = (["cpu", "cuda:0"], ["tree", "hash"])
    param_names = ["device", "layout"]

    def setup(self, device, layout):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        leaves = np.indices((4, 4, 4)).reshape(3, -1).T
        leaves = leaves[(leaves[:, 0] + leaves[:, 1] + leaves[:, 2]) % 3 != 0]
        grid = sv.build_blocks(wp.array(leaves, wp.vec3i, device=device), layout=layout)
        yz = np.random.default_rng(861).uniform(4, 26, (1024, 2))
        self.origins = wp.array(
            np.column_stack((np.full(len(yz), -1.17), yz)), wp.vec3d, device=device, requires_grad=True
        )
        self.directions = wp.full(len(yz), wp.vec3d(1.2, 0.14, -0.08), device=device, requires_grad=True)
        self.bounds = (0, 0, 0), (32, 32, 32)
        self.path = sv.trace_rays(grid, self.origins, self.directions, *self.bounds)
        self.seed = wp.ones(len(self.path.lengths), float, device=device)
        replay = sv.replay_ray_geometry(self.path, self.origins, self.directions, *self.bounds)
        np.testing.assert_allclose(replay.lengths.numpy(), self.path.lengths.numpy(), rtol=1e-6)
        self.time_forward_backward(device, layout)

    def time_forward_backward(self, device, layout):
        self.origins.grad.zero_()
        self.directions.grad.zero_()
        with wp.Tape() as tape:
            replay = sv.replay_ray_geometry(self.path, self.origins, self.directions, *self.bounds)
        tape.backward(grads={replay.lengths: self.seed})
        wp.synchronize_device(device)
