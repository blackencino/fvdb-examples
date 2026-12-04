# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import itertools
import math
import unittest
from fractions import Fraction

import numpy as np
import warp as wp

import warp_spvol as sv


def _expected(previous, depth, confidence, transform, K, truncation):
    # Scaled Euclidean norms preserve finite spacing even when squaring it overflows.
    spacing = min(math.dist(col, (0, 0, 0)) for col in transform[:3, :3].T)
    radius = math.ceil(truncation / spacing)
    support = set(previous)
    for v, u in np.ndindex(depth.shape):
        if not (
            np.isfinite(depth[v, u]) and depth[v, u] > 0 and np.isfinite(confidence[v, u]) and confidence[v, u] > 0
        ):
            continue
        ray = np.linalg.solve(K, [u, v, 1.0]) * float(depth[v, u])
        world = np.linalg.solve(transform, [*ray, 1.0])[:3]
        # Add one half exactly; floating addition rounds nextafter(0.5, 0)
        # to an apparent tie before floor, which would allocate a different leaf.
        base = [math.floor(Fraction(float(v)) + Fraction(1, 2)) for v in world]
        for offset in itertools.product(range(-radius, radius + 1), repeat=3):
            q = tuple(c + d for c, d in zip(base, offset, strict=True))
            if min(q) >= -(2**31) and max(q) < 2**31:
                support.add(q)
    result = {}
    for p in support:
        z, old = previous.get(p, (0.0, 0.0))
        q = (transform @ [*p, 1])[:3]
        if q[2] > 0:
            u, v = (K @ q)[:2] / q[2]
            if 0 <= u < depth.shape[1] and 0 <= v < depth.shape[0]:
                d = depth[int(v), int(u)]
                w = confidence[int(v), int(u)]
                gap = float(d) - q[2]
                if np.isfinite(d) and d > 0 and np.isfinite(w) and w > 0 and gap > -truncation:
                    z = np.float32(
                        (float(z) * float(old) + float(w) * min(1, gap / truncation)) / (float(old) + float(w))
                    )
                    old = np.float32(old + w)
        result[p] = (z, old)
    return result


class TestDepthBand(unittest.TestCase):
    def test_multiview_oblique_and_invalid_pixels(self):
        d = np.array([[2.15, 2.65, np.nan, 0], [2.38, 1.9, 2.47, 3.1], [np.inf, 1.81, 2.6, 2.9]], np.float32)
        conf = np.array([[1, 0.5, 1, 1], [0, 0.25, 1.5, np.inf], [1, 0.75, 1.0, 1.5]], np.float32)
        K = np.array([[4.125, 0.2, 1.41], [0.0, 3.9, 1.17], [0, 0, 1]])
        trunc = 0.43
        for device in wp.get_devices():
            for layout in ("hash", "tree"):
                grid = sv.build_blocks(wp.empty(0, wp.vec3i, device=device), layout)
                val = wp.empty(0, float, device=device)
                weights = wp.empty_like(val)
                expected = {}
                for angle in (0, 0.53, -0.84):
                    c, s = np.cos(angle), np.sin(angle)
                    transform = np.eye(4)
                    transform[:3, :3] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.diag([0.3, 0.25, 0.275])
                    transform[:3, 3] = [-0.19 + 0.3 * s, 0.07, 2.41]
                    args = {
                        "voxel_to_camera": transform,
                        "intrinsics": K,
                        "truncation": trunc,
                        "pixel_weights": wp.array(conf, device=device),
                    }
                    grid, val, weights = sv.integrate_depth_map(grid, val, weights, wp.array(d, device=device), **args)
                    expected = _expected(expected, d, conf, transform, K, trunc)
                    pts = list(map(tuple, sv.active_voxels(grid).numpy()))
                    self.assertEqual(set(pts), set(expected))
                    ans = np.array([expected[p] for p in pts])
                    np.testing.assert_allclose(val.numpy(), ans[:, 0], rtol=1e-6, atol=2e-7)
                    np.testing.assert_array_equal(weights.numpy(), ans[:, 1])

    def test_rounding_and_empty(self):
        K = np.eye(3)
        for device in wp.get_devices():
            depth = wp.array([[1]], float, device=device)
            t = np.eye(4)
            t[:3, 3] = [1.5, 0.5, -0.5]
            g = sv.depth_band(depth, voxel_to_camera=t, intrinsics=K, truncation=0.15, layout="hash")
            p = sv.active_voxels(g).numpy()
            np.testing.assert_array_equal(p.min(axis=0), [-2, -1, 1])
            np.testing.assert_array_equal(p.max(axis=0), [0, 1, 3])
            for d, w in ((np.nan, 1), (0, 1), (-1, 1), (2, 0), (2, -1), (2, np.nan), (2, np.inf)):
                b = sv.depth_band(
                    wp.array([[d]], float, device=device),
                    pixel_weights=wp.array([[w]], float, device=device),
                    voxel_to_camera=t,
                    intrinsics=K,
                    truncation=1,
                )
                self.assertEqual(b.active_count, 0)
            t[0, 3] = 1e12
            with self.assertRaisesRegex(ValueError, "signed int32"):
                sv.depth_band(depth, voxel_to_camera=t, intrinsics=K, truncation=0.1)
            with self.assertRaisesRegex(ValueError, "invertible"):
                sv.depth_band(depth, voxel_to_camera=np.eye(4), intrinsics=np.diag([1.0, 0, 1]), truncation=1)
            with self.assertRaisesRegex(ValueError, "band exceeds"):
                sv.depth_band(depth, voxel_to_camera=np.eye(4), intrinsics=K, truncation=2**20)

    def test_near_half_pixel_and_clipped_lattice_support(self):
        low, high = -(2**31), 2**31 - 1
        depth = np.ones((1, 1), np.float32)
        for center in ((np.nextafter(0.5, 0), np.nextafter(-0.5, -1), 1.0), (low - 0.5, high + 0.25, 1.0)):
            transform = np.eye(4)
            transform[:3, 3] = np.array([0.0, 0.0, 1.0]) - center
            expected = _expected({}, depth, depth, transform, np.eye(3), 2.125)
            for device in wp.get_devices():
                band = sv.depth_band(
                    wp.array(depth, device=device),
                    voxel_to_camera=transform,
                    intrinsics=np.eye(3),
                    truncation=2.125,
                    layout="hash",
                )
                self.assertEqual(set(map(tuple, sv.active_voxels(band).numpy())), set(expected))

    def test_large_finite_voxel_spacing(self):
        transform = np.diag([1e200, 1e200, 1e200, 1.0])
        depth = np.ones((1, 1), np.float32)
        expected = _expected({}, depth, depth, transform, np.eye(3), 1e200)
        self.assertEqual(len(expected), 27)
        for device in wp.get_devices():
            grid = sv.depth_band(
                wp.array(depth, device=device),
                voxel_to_camera=transform,
                intrinsics=np.eye(3),
                truncation=1e200,
                layout="hash",
            )
            self.assertEqual(set(map(tuple, sv.active_voxels(grid).numpy())), set(expected))

    def test_reindex_and_differentiate(self):
        for device in wp.get_devices():
            # A pre-existing negative leaf gets a lower active bit in the same leaf after growth.
            grid = sv.build_from_voxels(
                wp.array([[-1, -1, 0], [23, 12, -3], [1, 0, 1]], wp.vec3i, device=device), "hash"
            )
            old = sv.active_voxels(grid).numpy()
            background = (23, 12, -3)
            vals = np.array([0.3 if tuple(p) == background else -0.2 for p in old], np.float32)
            prior = wp.array(vals, device=device, requires_grad=True)
            weights = wp.ones(len(vals), float, device=device)
            depth = wp.array([[2.0]], float, device=device, requires_grad=True)
            t = np.eye(4)
            t[:3, 3] = [0.1, 0.1, 1.25]
            with wp.Tape() as tape:
                new, v, count = sv.integrate_depth_map(
                    grid, prior, weights, depth, voxel_to_camera=t, intrinsics=np.eye(3), truncation=0.9
                )
            pts = sv.active_voxels(new).numpy()
            ix = {tuple(p): i for i, p in enumerate(pts)}
            seed = np.zeros(new.active_count, np.float32)
            seed[ix[background]] = 2
            seed[ix[(0, 0, 1)]] = 1
            tape.backward(grads={v: wp.array(seed, device=device)})
            np.testing.assert_array_equal(
                prior.grad.numpy(), np.array([2.0 if tuple(p) == background else 0.0 for p in old])
            )
            np.testing.assert_allclose(depth.grad.numpy(), [[1 / 0.9]], rtol=1e-6)
            self.assertEqual(v.numpy()[ix[background]], np.float32(0.3))
            self.assertEqual(count.numpy()[ix[background]], 1.0)
