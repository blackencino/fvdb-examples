# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import itertools
import unittest

import numpy as np
import warp as wp

from warp_spvol import active_voxels, build_from_voxels, convolution_stencil, sparse_convolution


def _dense_reference(points, extent, features, weights, bias, seed):
    # Scatter features and output cotangents to two small dense boxes. Shift each
    # kernel footprint independently of the sparse implementation's neighbor map.
    xyz = points - points.min(axis=0)
    shape = tuple(xyz.max(axis=0) + 1)
    index = tuple(xyz.T)
    left = (np.array(extent) - 1) // 2
    right = np.array(extent) - 1 - left
    padding = [*zip(left, right, strict=True), (0, 0)]
    dense = np.zeros((*shape, features.shape[1]), np.float64)
    dense[index] = features
    source = np.pad(dense, padding)
    grad_source = np.zeros_like(source)
    cotangent = np.zeros((*shape, bias.size))
    cotangent[index] = seed
    output = np.zeros_like(cotangent) + bias
    grad_weights = np.zeros_like(weights, dtype=np.float64)
    for k, offset in enumerate(itertools.product(*(range(n) for n in extent))):
        patch = tuple(slice(t, t + n) for t, n in zip(offset, shape, strict=True))
        output += source[patch] @ weights[k]
        grad_source[patch] += cotangent @ weights[k].T
        grad_weights[k] = source[patch].reshape(-1, features.shape[1]).T @ cotangent.reshape(-1, bias.size)
    return output[index], grad_source[tuple((xyz + left).T)], grad_weights, seed.sum(axis=0)


class TestConvolution(unittest.TestCase):
    def test_dense_cross_correlation_and_gradients(self):
        candidates = np.indices((6, 5, 4), dtype=np.int32).reshape(3, -1).T - [3, 2, 2]
        points = candidates[(candidates @ [1, 3, 2]) % 5 < 3]
        extent = (3, 2, 1)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    grid = build_from_voxels(wp.array(points, wp.vec3i, device=device), layout)
                    canonical = active_voxels(grid).numpy()
                    stencil = convolution_stencil(grid, extent)
                    rng = np.random.default_rng(354)
                    arrays = [
                        rng.standard_normal(shape).astype(np.float32)
                        for shape in ((len(points), 3), (6, 3, 5), (5,), (len(points), 5))
                    ]
                    features, weights, bias, seed = arrays
                    expected = _dense_reference(canonical, extent, features, weights, bias, seed)
                    x, w, b = [wp.array(a, float, device=device, requires_grad=True) for a in arrays[:-1]]
                    with wp.Tape() as tape:
                        out = sparse_convolution(stencil, x, w, bias=b)
                    tape.backward(grads={out: wp.array(seed, float, device=device)})
                    for actual, want in zip([out, x.grad, w.grad, b.grad], expected, strict=True):
                        np.testing.assert_allclose(actual.numpy(), want, rtol=1e-5, atol=1e-5)
                    direction = [rng.normal(size=a.shape).astype(np.float32) for a in arrays[:-1]]
                    eps = 0.005
                    obj = []
                    for sign in (-1, 1):
                        xp, wp_, bp = [
                            wp.array(a + eps * sign * d, float, device=device)
                            for a, d in zip(arrays[:-1], direction, strict=True)
                        ]
                        obj.append(
                            (sparse_convolution(stencil, xp, wp_, bias=bp).numpy().astype(np.float64) * seed).sum()
                        )
                    derivative = sum((a.grad.numpy() * d).sum() for a, d in zip((x, w, b), direction, strict=True))
                    self.assertAlmostEqual(float(derivative), float((obj[1] - obj[0]) / (2 * eps)), delta=0.01)

    def test_lattice_limits_and_missing_taps(self):
        low, high = -(2**31), 2**31 - 1
        for device in wp.get_devices():
            grid = build_from_voxels(wp.array([(low, 0, 0), (high, 0, 0)], wp.vec3i, device=device), "hash")
            stencil = convolution_stencil(grid, (3, 1, 1))
            np.testing.assert_array_equal(stencil.numpy(), [[-1, 0, -1], [-1, 1, -1]])
            values = wp.full((2, 1), 3.0, device=device)
            weights = wp.array(np.array([np.nan, 2, np.inf]).reshape(3, 1, 1), float, device=device)
            np.testing.assert_array_equal(sparse_convolution(stencil, values, weights).numpy(), [[6], [6]])

    def test_empty_and_invalid(self):
        for device in wp.get_devices():
            grid = build_from_voxels(wp.empty(0, wp.vec3i, device=device))
            stencil = convolution_stencil(grid, 1)
            x = wp.empty((0, 2), float, device=device)
            w = wp.ones((1, 2, 4), float, device=device)
            self.assertEqual(sparse_convolution(stencil, x, w).shape, (0, 4))
            for bad in (0, (1, 1), (2, 1, -1), (2.5, 1, 3), 32768):
                with self.assertRaisesRegex(ValueError, "kernel_size"):
                    convolution_stencil(grid, bad)
            with self.assertRaisesRegex(ValueError, "weights"):
                sparse_convolution(stencil, x, wp.ones((2, 1, 4), float, device=device))
            with self.assertRaisesRegex(ValueError, "bias"):
                sparse_convolution(stencil, x, w, bias=wp.empty(3, float, device=device))

    def test_output_row_addressing(self):
        # Empty input channels need no storage. The output still needs an addressable row.
        stencil = wp.zeros((2, 1), int, device="cpu")
        features = wp.empty((2, 0), float, device="cpu")
        weights = wp.empty((1, 0, 2**29), float, device="cpu")
        with self.assertRaisesRegex(ValueError, "byte stride"):
            sparse_convolution(stencil, features, weights)

    def test_wide_partial_tiles_and_ignored_nonfinite_taps(self):
        rng = np.random.default_rng(615)
        n, cin, cout = 19, 17, 21
        ids = np.column_stack((np.full(n, -1), np.arange(n), np.arange(n)[::-1])).astype(np.int32)
        x = rng.normal(size=(n, cin)).astype(np.float32)
        w = rng.normal(size=(3, cin, cout)).astype(np.float32)
        w[0] = np.nan
        bias = rng.normal(size=cout).astype(np.float32)
        seed = rng.normal(size=(n, cout)).astype(np.float32)
        expected = x @ w[1] + x[::-1] @ w[2] + bias
        dx = seed @ w[1].T + seed[::-1] @ w[2].T
        dw = np.stack([np.zeros_like(w[0]), x.T @ seed, x[::-1].T @ seed])
        for device in wp.get_devices():
            stencil = wp.array(ids, int, device=device)
            # Striding the channel axis exercises the gather, weight and bias tile loads
            # without imposing a contiguous-array precondition on callers.
            xb, wb, bb = [
                wp.array(np.repeat(a, 2, axis=-1), float, device=device, requires_grad=True) for a in (x, w, bias)
            ]
            inputs = (xb[:, ::2], wb[:, :, ::2], bb[::2])
            with wp.Tape() as tape:
                y = sparse_convolution(stencil, inputs[0], inputs[1], bias=inputs[2])
            tape.backward(grads={y: wp.array(seed, float, device=device)})
            for result, reference in zip(
                (y, *(a.grad for a in inputs)), (expected, dx, dw, seed.sum(axis=0)), strict=True
            ):
                np.testing.assert_allclose(result.numpy(), reference, atol=2e-5, rtol=2e-5)
