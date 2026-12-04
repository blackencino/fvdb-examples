# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Compare fixed and cone-adaptive intervals to fVDB's resident ray sampler."""

import importlib
import importlib.util
import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


class TestNativeRaySampling(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires fVDB")
    def test_midpoint_selected_bins(self):
        fvdb = importlib.import_module("fvdb")
        for device in wp.get_devices():
            coords = wp.array([[x, 0, 0] for x in (0, 1, 4, 6, 7)], wp.vec3i, device=device)
            o = wp.array([[-0.5, 0.5, 0.5]] * 4 + [[-0.5, 2, 0.5]], wp.vec3d, device=device)
            d = wp.full(5, wp.vec3d(1, 0, 0), device=device)
            near = wp.array([0.25, 0.625, 0, 6.75, 0.1], wp.float64, device=device)
            far = wp.array([7.125, 6.875, 8.25, 7.0, 5], wp.float64, device=device)
            wp.synchronize_device(device)
            native = fvdb.Grid.from_ijk(wp.to_torch(coords), origin=0.5)
            args = [wp.to_torch(x) for x in (o, d, near, far)]
            for angle in (0.0, 0.125, 0.23):
                reference = native.uniform_ray_samples(*args, 0.75, angle, include_end_segments=False)
                centers = native.uniform_ray_samples(
                    *args, 0.75, angle, include_end_segments=False, return_midpoints=True
                )
                for layout in ("tree", "hash"):
                    grid = sv.build_from_voxels(coords, layout)
                    path = sv.trace_rays(grid, o, d, (0, 0, 0), (8, 1, 1))
                    offsets, bins = sv.uniform_ray_samples(
                        path, 0.75, t_min=near, t_max=far, cone_angle=angle, mode="midpoint"
                    )
                    data = bins.numpy()
                    np.testing.assert_array_equal(offsets.numpy(), reference.joffsets.cpu().numpy())
                    np.testing.assert_allclose(data, reference.jdata.cpu().numpy(), rtol=0, atol=2e-6)
                    np.testing.assert_allclose(data.mean(1), centers.jdata.cpu().numpy().ravel(), rtol=0, atol=2e-6)

    @unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires fVDB")
    def test_per_ray_near_far(self):
        fvdb = importlib.import_module("fvdb")
        for device in wp.get_devices():
            coords = wp.array([[i, 0, 0] for i in (*range(5), *range(7, 12))], wp.vec3i, device=device)
            grid = sv.build_from_voxels(coords)
            wp.synchronize_device(device)
            native = fvdb.Grid.from_ijk(wp.to_torch(coords), origin=0.5)
            origins = wp.array([[-1, 0.5, 0.5]] * 5 + [[-1, 2, 0.5]], wp.vec3d, device=device)
            directions = wp.full(6, wp.vec3d(1, 0, 0), device=device)
            rows = sv.trace_rays(grid, origins, directions, (0, 0, 0), (12, 1, 1))
            near = wp.array([0.0, 1.5, 4, 6.5, 8.25, 3], wp.float64, device=device)
            far = wp.array([1.83, 10.1, 6, 7.3, 12.9, 10], wp.float64, device=device)
            # On the fixed-step path use near values on the shared global lattice.
            for angle in (0.0, 0.12):
                args = [wp.to_torch(x) for x in (origins, directions, near, far)]
                result = native.uniform_ray_samples(*args, 0.25, angle)
                offsets, bins = sv.uniform_ray_samples(rows, 0.25, t_min=near, t_max=far, cone_angle=angle)
                np.testing.assert_array_equal(offsets.numpy(), result.joffsets.cpu().numpy())
                np.testing.assert_allclose(bins.numpy(), result.jdata.cpu().numpy(), atol=2e-6, rtol=0)

    @unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires fVDB")
    def test_cone_distance_and_phase(self):
        torch = importlib.import_module("torch")
        fvdb = importlib.import_module("fvdb")
        points = [[i, 0, 0] for i in (*range(3, 9), *range(15, 23))]
        for device in wp.get_devices():
            dev = str(device)
            coords = wp.array(points, wp.vec3i, device=device)
            grid = sv.build_from_voxels(coords)
            wp.synchronize_device(device)
            native = fvdb.Grid.from_ijk(wp.to_torch(coords), origin=0.5)
            origins = wp.array([[0, 0.5, 0.5], [0, 2, 0.5], [24, 0.5, 0.5], [0, 0.5, 0.5]], wp.vec3d, device=device)
            directions = wp.array([[1, 0, 0], [1, 0, 0], [-1, 0, 0], [2, 0, 0]], wp.vec3d, device=device)
            rows = sv.trace_rays(grid, origins, directions, (3, 0, 0), (23, 1, 1))
            for near, far, step, angle in ((0, 30, 0.5, 0.25), (0.125, 19.7, 0.5, 0.25), (0, 30, 0.7, 0.15)):
                offsets, bins = sv.uniform_ray_samples(rows, step, cone_angle=angle, t_min=near, t_max=far)
                result = native.uniform_ray_samples(
                    wp.to_torch(origins),
                    wp.to_torch(directions),
                    torch.full((4,), near, dtype=torch.float64, device=dev),
                    torch.full((4,), far, dtype=torch.float64, device=dev),
                    step,
                    angle,
                )
                data, native_rows = result.jdata.cpu().numpy(), result.joffsets.cpu().numpy()
                values, warp_rows = bins.numpy(), offsets.numpy()
                for i in range(4):
                    reference = data[native_rows[i] : native_rows[i + 1]]
                    if i == 2:
                        # The negative-direction native HDDA can extend the entry by
                        # 9e-7 and emit a sliver before the exact voxel boundary.
                        reference = reference[reference[:, 1] - reference[:, 0] >= 1e-6]
                    # fVDB v0.6.0 returns each cone step as float even for double rays.
                    np.testing.assert_allclose(reference, values[warp_rows[i] : warp_rows[i + 1]], atol=2e-6, rtol=0)

    @unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires fVDB")
    def test_matched_default(self):
        torch = importlib.import_module("torch")
        fvdb = importlib.import_module("fvdb")
        points = [[0, 0, 0], [1, 0, 0], [3, 0, 0]]
        for device in wp.get_devices():
            dev = str(device)
            grid = sv.build_from_voxels(wp.array(points, wp.vec3i, device=device))
            # fVDB intersects center-based voxels, whereas trace_rays uses integer
            # lower corners. A half-voxel world origin puts their bounds in register.
            native = fvdb.Grid.from_ijk(torch.tensor(points, dtype=torch.int32, device=dev), origin=0.5)
            origins = wp.array([[-0.25, 0.5, 0.5], [-0.25, 2, 0.5]], wp.vec3d, device=device)
            directions = wp.full(2, wp.vec3d(1, 0, 0), device=device)
            rows = sv.trace_rays(grid, origins, directions, (0, 0, 0), (4, 1, 1))
            for step in (0.25, 0.75, 8.0):
                offsets, bins = sv.uniform_ray_samples(rows, step)
                result = native.uniform_ray_samples(
                    wp.to_torch(origins),
                    wp.to_torch(directions),
                    torch.zeros(2, dtype=torch.float64, device=dev),
                    torch.full((2,), 8.0, dtype=torch.float64, device=dev),
                    step,
                )
                np.testing.assert_array_equal(result.joffsets.cpu().numpy(), offsets.numpy())
                np.testing.assert_allclose(result.jdata.cpu().numpy(), bins.numpy(), atol=1e-7, rtol=0)

    @unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires fVDB")
    def test_first_active_matches_one_voxel_native_query(self):
        fvdb = importlib.import_module("fvdb")
        for device in wp.get_devices():
            cells = wp.array([[-3, 0, 0], [2, 1, 0], [4, 1, 0], [7, 1, 0]], wp.vec3i, device=device)
            grid = fvdb.Grid.from_ijk(wp.to_torch(cells), origin=0.5)
            o = wp.array([[-4, 0.5, 0.5], [-4, 1.5, 0.5], [2.5, 1.5, 0.5], [0, 3.5, 0.5]], wp.vec3d, device=device)
            d = wp.array([[1, 0, 0], [2, 0, 0], [1, 0, 0], [1, 0, 0]], wp.vec3d, device=device)
            oq, dq = wp.to_torch(o), wp.to_torch(d)
            hit = grid.rays_intersect_voxels(oq, dq).cpu().numpy()
            voxels, times = grid.voxels_along_rays(oq, dq, max_voxels=1, return_ijk=True)
            for layout in ("tree", "hash"):
                resident = sv.build_from_voxels(cells, layout)
                rank, interval = sv.first_active(resident, o, d, (-3, 0, 0), (8, 2, 1))
                ids = rank.numpy()
                np.testing.assert_array_equal(ids >= 0, hit)
                np.testing.assert_array_equal(sv.active_voxels(resident).numpy()[ids[hit]], voxels.jdata.cpu().numpy())
                np.testing.assert_allclose(interval.numpy()[hit], times.jdata.cpu().numpy(), rtol=0, atol=1e-6)
