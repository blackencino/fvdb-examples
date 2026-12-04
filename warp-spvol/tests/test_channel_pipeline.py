# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Exercise learned multi-channel features across the sparse grid toolbox."""

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


def _reference(data, weights, fine, target, background_parent, origin):
    fine_set = {tuple(p) for p in fine}
    coarse = {}
    for p in fine:
        value = np.zeros(weights.shape[2], dtype=np.float64)
        for k, dx in enumerate((-1, 0, 1)):
            q = p + np.array((dx, 0, 0))
            if tuple(q) in fine_set:
                value += data[tuple(q - origin)] @ weights[k]
        key = tuple(p // 2)
        coarse[key] = coarse.get(key, 0) + value / 8
    image = np.zeros((*data.shape[:3], weights.shape[2]), dtype=np.float64)
    for p in target:
        image[tuple(p - origin)] = coarse.get(tuple(p // 2), coarse[background_parent])
    return image


class TestChannelPipeline(unittest.TestCase):
    @unittest.skipUnless(wp.is_cuda_available(), "requires CUDA graph capture")
    def test_replay_updates_features_and_gradients(self):
        device = wp.get_device("cuda:0")
        if not wp.is_mempool_enabled(device):
            self.skipTest("capturing temporary feature buffers requires the CUDA memory pool")
        coords = [(x, (x // 3) % 2, 0) for x in range(-11, 12)]
        fine = sv.build_from_voxels(wp.array(coords, wp.vec3i, device=device))
        coarse = sv.coarsen_grid(fine)
        fine_map, coarse_map = sv.index_map(fine, 0), sv.index_map(coarse, 0)
        stencil = sv.convolution_stencil(fine, (3, 1, 1))
        rng = np.random.default_rng(1207)
        x = wp.array(rng.normal(size=(len(coords), 17)), float, device=device, requires_grad=True)
        w = wp.array(rng.normal(size=(3, 17, 21)), float, device=device, requires_grad=True)
        seed = wp.array(rng.normal(size=(len(coords), 21)), float, device=device)

        def train():
            x.grad.zero_()
            w.grad.zero_()
            with wp.Tape() as tape:
                y = sv.sparse_convolution(stencil, x, w)
                pooled = sv.pool_features(fine_map, y, coarse)
                result = sv.inject_features(coarse_map, pooled, fine, factor=2)
            tape.backward(grads={result: seed})
            return result

        train()
        wp.synchronize_device(device)
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            replayed = train()
        for _ in range(2):
            x.assign(rng.normal(size=x.shape).astype(np.float32))
            w.assign(rng.normal(size=w.shape).astype(np.float32))
            eager = train()
            expected = [a.numpy() for a in (eager, x.grad, w.grad)]
            x.grad.fill_(123.0)
            w.grad.fill_(456.0)
            wp.capture_launch(capture.graph)
            for got, want in zip((replayed, x.grad, w.grad), expected, strict=True):
                np.testing.assert_allclose(got.numpy(), want, rtol=2e-5, atol=2e-5)

    def test_sparse_encoder_and_decoder(self):
        origin = np.array([-4, -2, 3])
        points = np.array([[-3, -1, 4], [-2, -1, 4], [-1, 0, 4], [0, 0, 4], [1, 0, 4], [3, 1, 4]], np.int32)
        # The final point has a missing parent and reads the aliased coarse background row.
        target = np.vstack([points, [3, -2, 4]])
        rng = np.random.default_rng(771)
        x = rng.normal(size=(8, 4, 3, 7)).astype(np.float32)
        w = rng.normal(size=(3, 7, 24)).astype(np.float32)
        seed = rng.normal(size=(8, 4, 3, 24)).astype(np.float32)
        dx, dw = rng.normal(size=x.shape), rng.normal(size=w.shape)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    fine = sv.build_from_voxels(wp.array(points, wp.vec3i, device=device), layout)
                    dest = sv.build_from_voxels(wp.array(target, wp.vec3i, device=device), layout)
                    coarse = sv.coarsen_grid(fine)
                    coarse_bg = tuple(sv.active_voxels(coarse).numpy()[0])
                    fine_map, coarse_map = sv.index_map(fine, 0), sv.index_map(coarse, 0)
                    stencil = sv.convolution_stencil(fine, (3, 1, 1))
                    dense = wp.array(x, float, device=device, requires_grad=True)
                    weights = wp.array(w, float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        rows = sv.inject_from_dense(fine, dense, origin=origin)
                        convolved = sv.sparse_convolution(stencil, rows, weights)
                        pooled = sv.pool_features(fine_map, convolved, coarse)
                        prolonged = sv.inject_features(coarse_map, pooled, dest, factor=2)
                        result = sv.inject_to_dense(dest, prolonged, x.shape[:3], origin=origin)
                    tape.backward(grads={result: wp.array(seed, float, device=device)})
                    x64, w64 = x.astype(np.float64), w.astype(np.float64)
                    expected = _reference(x64, w64, points, target, coarse_bg, origin)
                    np.testing.assert_allclose(result.numpy(), expected, atol=5e-6, rtol=2e-6)
                    # Check all layers in sequence, independently perturbing the image and weights.
                    for arr, direction in ((dense, dx), (weights, dw)):
                        eps = 1e-4
                        objective = []
                        for sign in (-1, 1):
                            xx = x64 + sign * eps * dx if arr is dense else x64
                            ww = w64 + sign * eps * dw if arr is weights else w64
                            pred = _reference(xx, ww, points, target, coarse_bg, origin)
                            objective.append((pred * seed).sum())
                        finite_difference = (objective[1] - objective[0]) / (2 * eps)
                        np.testing.assert_allclose(
                            (arr.grad.numpy() * direction).sum(), finite_difference, rtol=2e-5, atol=3e-5
                        )
