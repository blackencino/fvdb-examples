# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


def _grid(points, layout, device):
    return sv.build_from_voxels(wp.array(points, wp.vec3i, device=device), layout)


def _oracle(points, parents, rows, values, extent, stride, reduction, adjoints):
    volume = float(np.prod(extent, dtype=object))
    values = values.reshape(len(values), -1)
    out = np.full(adjoints.shape, 0 if reduction == "mean" else -np.inf, dtype=float)
    grad = np.zeros(values.shape, dtype=np.float64)
    for i, parent in enumerate(parents):
        lo = [int(x) * int(y) for x, y in zip(parent, stride, strict=True)]
        match = sorted(
            (tuple(p), row)
            for p, row in zip(points, rows, strict=True)
            if all(0 <= int(p[j]) - lo[j] < extent[j] for j in range(3))
        )
        if reduction == "mean":
            for _, row in match:
                out[i] += values[row].astype(float) / volume
                grad[row] += adjoints[i] / volume
        else:
            for c in range(values.shape[1]):
                best, win = -np.inf, -1
                for _, row in match:
                    if values[row, c] > best:
                        best, win = values[row, c], row
                if win >= 0:
                    out[i, c] = best
                    grad[win, c] += adjoints[i, c]
    return out, grad


class TestStridedPool(unittest.TestCase):
    def test_signed_windows_aliases_and_overlapping_adjoints(self):
        xyz = np.indices((11, 8, 7), dtype=np.int32).reshape(3, -1).T - [5, 4, 3]
        xyz = xyz[(xyz.sum(axis=1) % 4) != 0]
        targets = [(-2, -2, -2), (-1, -1, -1), (0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, -1), (50, 50, 50)]
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                fine = _grid(xyz, layout, device)
                coarse = _grid(targets, layout, device)
                points, parents = sv.active_voxels(fine).numpy(), sv.active_voxels(coarse).numpy()
                rows = (points[:, 0] - 2 * points[:, 1] + points[:, 2]) % 19
                view = sv.index_map(fine, 2, wp.array(rows, wp.int32, device=device))
                data = np.float32([[j - 10, (j % 4) - 5, 2] for j in range(view.feature_count)])
                for extent, stride in [((4, 3, 2), (2, 1, 2)), ((3, 1, 2), (4, 2, 1)), ((81, 72, 3), (2, 1, 2))]:
                    for reduction in ("mean", "max"):
                        for dtype, width in [(wp.vec3, 3), (wp.float32, 1), (wp.float32, 3)]:
                            stored = data[:, 0] if width == 1 else data
                            values = wp.array(stored, dtype, device=device, requires_grad=True)
                            seeds = np.arange(1, len(parents) * width + 1, dtype=np.float32).reshape(-1, width)
                            forward, backward = _oracle(points, parents, rows, stored, extent, stride, reduction, seeds)
                            with wp.Tape() as tape:
                                out = sv.pool_features(view, values, coarse, extent, stride=stride, reduction=reduction)
                            tape.backward(
                                grads={out: wp.array(seeds.ravel() if width == 1 else seeds, dtype, device=device)}
                            )
                            np.testing.assert_allclose(
                                out.numpy().reshape(forward.shape), forward, rtol=2e-6, atol=1e-7
                            )
                            np.testing.assert_allclose(
                                values.grad.numpy().reshape(backward.shape), backward, rtol=3e-6, atol=1e-7
                            )

    def test_shared_winner_gradient(self):
        for device in wp.get_devices():
            points = [(0, 0, 0), (1, 0, 0), (2, 0, 0)]
            fine = _grid(points, "tree", device)
            parents = _grid(points[:2], "tree", device)
            source = sv.index_map(fine, 0)
            x = sv.active_voxels(fine).numpy()[:, 0]
            target = sv.active_voxels(parents).numpy()[:, 0]
            base = np.float32([1, 5, 3])[x]
            seeds = np.float32([2, 8])[target]
            for mode, derivative in (("mean", 5), ("max", 10)):
                values = wp.array(base, device=device, requires_grad=True)
                with wp.Tape() as tape:
                    output = sv.pool_features(source, values, parents, (2, 1, 1), stride=1, reduction=mode)
                tape.backward(grads={output: wp.array(seeds, device=device)})
                self.assertEqual(values.grad.numpy()[x == 1].item(), derivative)
                losses = []
                for shift in (-1 / 64, 1 / 64):
                    data = base + np.float32(shift) * (x == 1)
                    perturbed = wp.array(data, device=device)
                    y = sv.pool_features(source, perturbed, parents, (2, 1, 1), stride=1, reduction=mode)
                    losses.append(y.numpy() @ seeds)
                self.assertEqual(float(losses[1] - losses[0]) * 32, derivative)

    def test_dyadic_mean_rounds_after_summing(self):
        tiny = np.nextafter(np.float32(0), np.float32(1))
        pts = np.indices((2, 2, 2), dtype=np.int32).reshape(3, -1).T
        for device in wp.get_devices():
            grid = _grid(pts, "tree", device)
            coarse = _grid([(0, 0, 0)], "tree", device)
            view = sv.index_map(grid, 0)
            values = wp.array(np.tile([tiny, np.finfo(np.float32).max], (8, 1)), device=device)
            for stride in (1, 2):
                out = sv.pool_features(view, values, coarse, 2, stride=stride)
                np.testing.assert_array_equal(out.numpy()[0], [tiny, np.finfo(np.float32).max])

    def test_large_footprints_and_outside_lattice(self):
        m = 2**31 - 1
        for device in wp.get_devices():
            fine = _grid([(0, 1, 0), (m, 0, 0), (-m - 1, 0, 0)], "hash", device)
            pts = sv.active_voxels(fine).numpy()
            vals = wp.array(np.float32([3 if p[0] == 0 else 5 for p in pts]), device=device, requires_grad=True)
            source = sv.index_map(fine, 0)
            coarse = _grid([(0, 0, 0), (1, 0, 0), (-2, 0, 0), (m, m, m)], "tree", device)
            pq = sv.active_voxels(coarse).numpy()
            for reduction in ("mean", "max"):
                out = sv.pool_features(source, vals, coarse, (m, m, m), stride=(m, 0, m), reduction=reduction)
                expected, _ = _oracle(
                    pts, pq, np.arange(len(vals)), vals.numpy(), (m, m, m), (m, m, m), reduction, np.ones((len(pq), 1))
                )
                np.testing.assert_allclose(out.numpy(), expected[:, 0], rtol=2e-6, atol=0)
            for extent, stride in [((1, 1, 0), 1), ((1, 2), 1), (1, -1), (1, (2**31, 1, 1)), (2.5, 1)]:
                with self.assertRaises(ValueError):
                    sv.pool_features(source, vals, coarse, extent, stride=stride)
