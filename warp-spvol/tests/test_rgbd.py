# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


class TestRGBD(unittest.TestCase):
    def test_grow_and_fuse_multiview_features(self):
        channels = 13
        k = [[3, 0, 0.5], [0, 3, 0.5], [0, 0, 1]]
        planes = np.array([[3, 3.125, 3], [3.25, 3.25, 3]], np.float32)
        y, x, c = np.indices((*planes.shape, channels))
        image = (x + 3 * y + c / 16).astype(np.float32)
        # The second view sees a new strip of the plane and reobserves old rows.
        poses = [np.eye(4), np.eye(4)]
        poses[1][0, 3] = -1.125
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    g = sv.build_from_voxels(wp.empty(0, wp.vec3i, device=device), layout)
                    v = w = wp.empty(0, float, device=device)
                    features = wp.empty((0, channels), float, device=device)
                    previous = {}
                    counts = []
                    for frame, pose in enumerate(poses):
                        color = image + frame * 0.375
                        conf = np.full(planes.shape, 1 + frame * 2, np.float32)
                        conf[0, 0] = 0
                        g, v, w, features = sv.integrate_depth_map(
                            g,
                            v,
                            w,
                            wp.array(planes, device=device),
                            voxel_to_camera=pose,
                            intrinsics=k,
                            truncation=1,
                            features=features,
                            feature_image=wp.array(color, device=device),
                            pixel_weights=wp.array(conf, device=device),
                        )
                        xyz = sv.active_voxels(g).numpy()
                        counts.append(len(xyz))
                        camera = xyz + pose[:3, 3]
                        uv = (camera @ np.asarray(k).T)[:, :2] / camera[:, 2:]
                        blend = []
                        for point, q, (u, t) in zip(xyz, camera, uv, strict=True):
                            old, total = previous.get(tuple(point), (np.zeros(channels), 0.0))
                            if 0 <= u < planes.shape[1] and 0 <= t < planes.shape[0] and q[2] > 0:
                                row, col = int(t), int(u)
                                new = conf[row, col]
                                if new > 0 and planes[row, col] - q[2] > -1:
                                    old = (total * old + new * color[row, col]) / (total + new)
                                    total += new
                            previous[tuple(point)] = (old, total)
                            blend.append(old)
                        np.testing.assert_allclose(features.numpy(), blend, atol=1e-6, rtol=1e-6)
                        np.testing.assert_array_equal(w.numpy(), [previous[tuple(p)][1] for p in xyz])
                    self.assertGreater(counts[1], counts[0])
                    self.assertTrue(np.any(w.numpy() == 4))

    def test_gradients_and_unknown_features(self):
        for device in wp.get_devices():
            with self.subTest(device=device):
                self._check_gradients_and_unknown_features(device)

    def _check_gradients_and_unknown_features(self, device):
        prior_np = np.array([[1.0, 2.0, 4.0], [2.0, 4.0, 8.0]], np.float32)
        image_np = np.array([[[0.5, -1.0, 3.0]]], np.float32)
        seeds_np = np.array([[1.0, -0.5, 0.25], [-0.25, 1.0, 0.5]], np.float32)
        grid = sv.build_from_voxels(wp.array([[0, 0, 2], [0, 0, 3]], wp.vec3i, device=device))
        depth = wp.full((1, 1), 3.0, device=device, requires_grad=True)
        v = wp.zeros(2, float, device=device)

        def array(x):
            return wp.array(x, float, device=device, requires_grad=True)

        prior, image = array(prior_np), array(image_np)
        weights_np = np.array([0.0, 2.0], np.float32)
        weights, confidence = array(weights_np), array([[3.0]])

        def fuse(features, picture, confidence):
            return sv.integrate_tsdf(
                grid,
                v,
                weights,
                depth,
                voxel_to_camera=np.eye(4),
                intrinsics=np.eye(3),
                truncation=2,
                features=features,
                feature_image=picture,
                pixel_weights=confidence,
            )[2]

        with wp.Tape() as tape:
            out = fuse(prior, image, confidence)
        tape.backward(grads={out: wp.array(seeds_np, device=device)})
        den = (weights_np + 3)[:, None]
        np.testing.assert_allclose(image.grad.numpy().reshape(3), (seeds_np * 3 / den).sum(0), atol=1e-6)
        np.testing.assert_allclose(prior.grad.numpy(), seeds_np * weights_np[:, None] / den, atol=1e-6)
        np.testing.assert_allclose(
            weights.grad.numpy(), (seeds_np * 3 * (prior_np - image_np[0]) / den**2).sum(1), atol=1e-6
        )
        np.testing.assert_array_equal(depth.grad.numpy(), 0)
        step = 0.01

        def loss(weight):
            return float(np.sum(fuse(prior, image, array([[weight]])).numpy() * seeds_np))

        numerical = (loss(3 + step) - loss(3 - step)) / (2 * step)
        self.assertAlmostEqual(confidence.grad.numpy().item(), numerical, delta=3e-5)
        unknown = prior_np.copy()
        unknown[0] = np.nan, np.inf, -np.inf
        out = fuse(array(unknown), image, confidence)
        np.testing.assert_array_equal(out.numpy()[0], image_np[0, 0])

    def test_uint8_and_validation(self):
        for device in wp.get_devices():
            with self.subTest(device=device):
                self._check_uint8_and_validation(device)

    def _check_uint8_and_validation(self, device):
        grid = sv.build_from_voxels(wp.array([[0, 0, 2]], wp.vec3i, device=device))
        v = wp.zeros(1, float, device=device)
        weights = wp.ones(1, float, device=device)
        prior = wp.array([[254, 11, 0]], wp.uint8, device=device)
        observed = wp.array([[[1, 0, 253]]], wp.uint8, device=device)

        def fuse(f, im):
            return sv.integrate_tsdf(
                grid,
                v,
                weights,
                wp.full((1, 1), 2.0, device=device),
                voxel_to_camera=np.eye(4),
                intrinsics=np.eye(3),
                truncation=1.0,
                features=f,
                feature_image=im,
            )

        values, count, color = fuse(prior, observed)
        self.assertEqual(color.dtype, wp.uint8)
        np.testing.assert_array_equal(color.numpy(), [[127, 5, 126]])
        np.testing.assert_array_equal(count.numpy(), [2])
        np.testing.assert_array_equal(values.numpy(), [0])
        for a, b in (
            (None, observed),
            (prior, None),
            (prior, wp.zeros((1, 1, 2), wp.uint8, device=device)),
            (prior, wp.zeros((1, 1, 3), float, device=device)),
        ):
            with self.assertRaises(ValueError):
                fuse(a, b)
