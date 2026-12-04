# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import unittest

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol.examples.affine_sampling import sample_world

from . import benchmark_point_transfer


@unittest.skipUnless(importlib.util.find_spec("fvdb"), "requires the native fVDB operators")
class TestNativePointTransfer(unittest.TestCase):
    def test_translated_anisotropic_world_coordinates(self):
        fvdb = importlib.import_module("fvdb")
        torch = importlib.import_module("torch")
        coords = np.indices((8, 8, 8), dtype=np.int32).reshape(3, -1).T.copy()
        scale = (0.5, 2.0, 4.0)
        origin = (5.0, -7.0, 3.25)
        local = np.array([[1.25, 3.5, 6.125], [6.375, 1.75, 2.25], [-0.25, 2.25, 4.5], [9.25, 1.5, 1.5]])
        world = (local * scale + origin).astype(np.float32)
        weights = np.float32([0.5, -2, 1.5, 0.25])
        for device in wp.get_devices():
            grid = fvdb.Grid.from_ijk(torch.as_tensor(coords, device=device.alias), voxel_size=scale, origin=origin)
            native_coords = grid.ijk.cpu().numpy()
            order = np.lexsort(native_coords.T[::-1])
            native_field = torch.tensor(native_coords @ [0.25, 0.5, -1.0], dtype=torch.float32, device=device.alias)
            native_field.requires_grad_(True)
            native_points = torch.tensor(world, device=device.alias)
            values, jacobian = grid.sample_trilinear_with_grad(native_points, native_field[:, None])
            seeds = torch.tensor(weights[:, None], device=device.alias)
            values.backward(seeds)
            np.testing.assert_allclose(grid.world_to_voxel(native_points).cpu().numpy(), local)
            np.testing.assert_allclose(
                grid.voxel_to_world(torch.as_tensor(local, device=device.alias)).cpu().numpy(), world
            )
            for layout in ("tree", "hash"):
                with self.subTest(device=str(device), layout=layout):
                    blocks = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device), layout)
                    samples = wp.array(coords @ [0.25, 0.5, -1.0], float, device=device, requires_grad=True)
                    field = sv.value_field(blocks, samples)
                    points = wp.array(world, wp.vec3d, device=device, requires_grad=True)
                    sampled = wp.empty(len(points), float, device=device, requires_grad=True)
                    inverse = wp.inverse(wp.mat44d(np.diag([*scale, 1])))
                    with wp.Tape() as tape:
                        wp.launch(
                            sample_world,
                            len(points),
                            [field, points, wp.vec3d(origin), inverse, sampled],
                            device=device,
                        )
                    tape.backward(grads={sampled: wp.array(weights, device=device)})
                    np.testing.assert_allclose(sampled.numpy(), values.detach().cpu().numpy()[:, 0], atol=1e-6)
                    np.testing.assert_allclose(
                        points.grad.numpy(), jacobian.detach().cpu().numpy()[:, 0, :] * weights[:, None], atol=1e-6
                    )
                    np.testing.assert_allclose(samples.grad.numpy(), native_field.grad.cpu().numpy()[order], atol=1e-6)

    def test_sparse_sample_and_deposit(self):
        for mode in ("nearest", "linear", "bezier"):
            native = benchmark_point_transfer.PointTransfer()
            native.setup("fvdb", mode)
            native.field.requires_grad_(mode == "nearest")
            values = native.sample(native.points, native.field)
            sampled = values.detach().cpu().numpy()
            if mode == "nearest":
                values.backward(native.particles)
                deposited = native.field.grad.cpu().numpy()[native.order]
            else:
                deposited = native.deposit(native.points, native.particles).cpu().numpy()[native.order]
            for layout in ("tree", "hash"):
                with self.subTest(mode=mode, layout=layout):
                    case = benchmark_point_transfer.PointTransfer()
                    case.setup(layout, mode)
                    np.testing.assert_allclose(case.sample(case.points, case.field).numpy(), sampled, atol=1e-5)
                    result = case.deposit(case.points, case.particles).numpy()[case.order]
                    np.testing.assert_allclose(result, deposited, rtol=2e-5, atol=2e-5)

    def test_native_jacobian_and_feature_adjoint(self):
        torch = importlib.import_module("torch")

        for mode in ("linear", "bezier"):
            native = benchmark_point_transfer.PointTransfer()
            native.setup("fvdb", mode)
            native.field.requires_grad_(True)
            y, g = native.sample_with_grad(native.points, native.field)
            rng = np.random.default_rng(1710)
            dy = rng.standard_normal(y.shape).astype(np.float32)
            dg = rng.standard_normal(g.shape).astype(np.float32)
            torch.autograd.backward(
                [y, g], [torch.as_tensor(dy, device=y.device), torch.as_tensor(dg, device=g.device)]
            )
            df = native.field.grad.cpu().numpy()[native.order]
            for layout in ("tree", "hash"):
                with self.subTest(mode=mode, layout=layout):
                    case = benchmark_point_transfer.PointTransfer()
                    case.setup(layout, mode)
                    case.field.requires_grad = True
                    with wp.Tape() as tape:
                        values, slopes = case.sample_with_grad(case.points, case.field)
                    tape.backward(
                        grads={
                            values: wp.array(dy, device=case.device),
                            slopes: wp.array(dg, wp.vec3, device=case.device),
                        }
                    )
                    np.testing.assert_allclose(values.numpy(), y.detach().cpu().numpy(), rtol=2e-5, atol=1e-5)
                    np.testing.assert_allclose(slopes.numpy(), g.detach().cpu().numpy(), rtol=2e-5, atol=1e-5)
                    np.testing.assert_allclose(case.field.grad.numpy()[case.order], df, rtol=2e-5, atol=2e-5)

    def test_point_support_grid(self):
        fvdb = importlib.import_module("fvdb")
        torch = importlib.import_module("torch")
        p = np.random.default_rng(3347).uniform(-32, 32, (2048, 3)).astype(np.float32)
        p = np.concatenate((p, p[:32], np.array([[0, 0, 0], [-8, 3, -2], [7.25, -0.75, 0]], np.float32)))
        for device in wp.get_devices():
            pts = wp.array(p, wp.vec3, device=device)
            for support, constructor in (
                ("voxel", fvdb.Grid.from_points),
                ("linear", fvdb.Grid.from_nearest_voxels_to_points),
            ):
                native = constructor(torch.as_tensor(p, device=device.alias))
                reference = set(map(tuple, native.ijk.cpu().numpy()))
                for layout in ("tree", "hash"):
                    with self.subTest(device=device, support=support, layout=layout):
                        grid = sv.build_from_points(pts, support=support, layout=layout)
                        self.assertEqual(set(map(tuple, sv.active_voxels(grid).numpy())), reference)
