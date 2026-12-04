# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Check complete depth reconstruction against geometry visible only to held-out cameras."""

import importlib.util
import os
import unittest

import numpy as np
import warp as wp

import warp_spvol as sv

from . import benchmark_scan_depth as scan


def spatial_samples(grid, values, resolution, native=False):
    """Order the known samples by coordinate, independent of each backend's compact ranks."""
    points = grid.ijk.cpu().numpy() if native else sv.active_voxels(grid).numpy()
    samples = values.cpu().numpy() if native else values.numpy()
    # The sensors and the full TSDF band fit inside this box in the test rig.
    keys = np.ravel_multi_index((points + 2 * resolution).T, (4 * resolution + 1,) * 3)
    order = np.argsort(keys)
    return keys[order], samples.reshape(-1)[order]


def rendered_box(data, half_width):
    """Intersect pinhole rays with three pairs of slabs, independent of the triangle renderer."""
    n = data.resolution
    y, x = (np.indices((n, n)) + 0.5 - n / 2) / data.focal
    rays = np.stack((x, y, np.ones_like(x)), axis=-1)
    images = []
    for pose in data.held:
        direction = rays @ pose[:3, :3].T
        a = (-half_width - pose[:3, 3]) / direction
        b = (half_width - pose[:3, 3]) / direction
        enter, leave = np.min([a, b], axis=0).max(axis=2), np.max([a, b], axis=0).min(axis=2)
        images.append(np.where(enter <= leave, enter, 0))
    return np.stack(images)


class TestHeldOutDepth(unittest.TestCase):
    def test_analytic_box(self):
        half = np.array([6.7, 8.2, 5.55])
        points = (2 * np.indices((2, 2, 2)).reshape(3, -1).T - 1) * half
        faces = []
        for axis in range(3):
            for side in range(2):
                a, b, c, d = np.flatnonzero((points[:, axis] > 0) == side)
                faces.extend([[a, b, c], [b, d, c]])
        data = scan.DepthViews(points, np.array(faces), 32, "cpu")
        reference = rendered_box(data, half)
        np.testing.assert_allclose(data.targets, reference, atol=2e-5, rtol=2e-6)
        for layout in ("tree", "hash"):
            with self.subTest(layout=layout):
                _, _, _, vertices, triangles = scan.Reconstruction(data, layout).run()
                quality = scan.scores(reference, data.render(vertices, triangles))
                self.assertGreater(quality["recall"], 0.90)
                self.assertGreater(quality["precision"], 0.90)
                self.assertLess(quality["median"], 0.5)
                self.assertLess(quality["p95"], 2.5)

    @unittest.skipUnless(os.environ.get("SPVOL_STUDY_DATA") and wp.is_cuda_available(), "requires the scans and CUDA")
    def test_stanford_held_out_views(self):
        for n in map(int, os.environ.get("SPVOL_DEPTH_RESOLUTIONS", "128").split(",")):
            for model in scan.SCANS:
                data = scan.DepthViews.from_scan(model, n, "cuda:0")
                implementations = ["tree", "hash"]
                if importlib.util.find_spec("fvdb"):
                    implementations.append("fvdb")
                for implementation in implementations:
                    with self.subTest(model=model, n=n, implementation=implementation):
                        _, known, samples, vertices, triangles = scan.Reconstruction(data, implementation).run()
                        pred = data.render(vertices, triangles)
                        quality = scan.scores(data.targets, pred)
                        self.assertGreater(quality["recall"], 0.90)
                        self.assertGreater(quality["precision"], 0.90)
                        self.assertLess(quality["median"], 0.6)
                        self.assertLess(quality["p95"], 3.0)
                        for target, rendered in zip(data.targets, pred, strict=True):
                            view = scan.scores(target, rendered)
                            self.assertGreater(min(view["recall"], view["precision"]), 0.95)
                            self.assertLess(view["p95"], 4.0)
                        if implementation == "tree":
                            reference = pred
                            tree = spatial_samples(known, samples, n)
                        elif implementation == "hash":
                            keys, vals = spatial_samples(known, samples, n)
                            np.testing.assert_array_equal(keys, tree[0])
                            np.testing.assert_array_equal(vals, tree[1])
                            np.testing.assert_allclose(pred, reference, rtol=1e-6, atol=2e-3)
                        else:
                            # Native allocates extra camera-local voxels around
                            # zero-depth misses. Compare the shared observed field
                            # and front surface without requiring identical support.
                            keys, vals = spatial_samples(known, samples, n, native=True)
                            _, left, right = np.intersect1d(tree[0], keys, assume_unique=True, return_indices=True)
                            self.assertGreater(len(left) / max(len(tree[0]), len(keys)), 0.99)
                            self.assertLess(np.quantile(abs(tree[1][left] - vals[right]), 0.999), 0.001)
                            parity = scan.scores(reference, pred)
                            self.assertGreater(min(parity["recall"], parity["precision"]), 0.999)
                            self.assertLess(parity["p95"], 0.005)
