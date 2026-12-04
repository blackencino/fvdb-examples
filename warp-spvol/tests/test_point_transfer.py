# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import itertools
import unittest
from functools import partial

import numpy as np
import warp as wp

import warp_spvol as sv

# Native fVDB tie order on the eight corners of a cell.
_CORNERS = np.array(
    [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)], dtype=np.int32
)


def _matrix(points, lookup, count, background, mode):
    result = np.zeros((len(points), count))
    for i, p in enumerate(points):
        if mode == "nearest":
            corners = _CORNERS + np.floor(p).astype(int)
            choices = [q for q in corners if tuple(q) in lookup]
            row = background
            if choices:
                nearest = min(choices, key=lambda q: np.linalg.norm(q - p))
                row = lookup[tuple(nearest)]
            if row >= 0:
                result[i, row] = 1
            continue
        if mode == "linear":
            center = np.floor(p).astype(int)
            f = p - center
            axes = np.stack((1 - f, f))
            base = center
        else:
            center = np.floor(p + 0.5).astype(int)
            f = p - center
            axes = np.stack(((0.5 - f) ** 2, 1.5 - 2 * f**2, (0.5 + f) ** 2))
            base = center - 1
        for offset in itertools.product(range(len(axes)), repeat=3):
            j = lookup.get(tuple(base + offset), background)
            if j >= 0:
                result[i, j] += np.prod(axes[list(offset), [0, 1, 2]])
    return result


class TestPointTransfer(unittest.TestCase):
    def test_values_and_adjoints(self):
        rng = np.random.default_rng(146)
        coords = np.indices((4, 3, 2)).reshape(3, -1).T - [9, 0, 1]
        coords = coords[np.arange(len(coords)) % 5 != 0]
        positions = np.array([[-8.31, 1.2, -0.47], [-6.1, 0.6, 0.35], [3.1, 0.1, -0.1]], np.float32)
        tangent = rng.standard_normal(positions.shape)
        seeds = rng.standard_normal((len(positions), 3)).astype("f4")
        for device in wp.get_devices():
            grid = sv.build_from_voxels(wp.array(coords, wp.vec3i, device=device), "hash")
            ranked = sv.active_voxels(grid).numpy()
            aliases = np.arange(len(ranked), dtype=np.int32) % 4
            view = sv.index_map(grid, 2, wp.array(aliases, device=device))
            for source, mapping, bg in ((grid, np.arange(len(ranked)), -1), (view, aliases, 2)):
                lut = dict(zip(map(tuple, ranked), mapping, strict=True))
                count = int(max(mapping)) + 1
                host = rng.standard_normal((count, 3)).astype("f4")
                for mode in ("nearest", "linear", "bezier"):
                    with self.subTest(device=device, indexed=bg >= 0, mode=mode):
                        p = wp.array(positions, wp.vec3, device=device, requires_grad=True)
                        f = wp.array(host, device=device, requires_grad=True)
                        s = wp.array(seeds, device=device, requires_grad=True)
                        transfer = _matrix(positions, lut, count, bg, mode)
                        with wp.Tape() as tape:
                            sampled = sv.sample_features(source, p, f, mode=mode)
                        tape.backward(grads={sampled: s})
                        np.testing.assert_allclose(sampled.numpy(), transfer @ host, atol=6e-6)
                        np.testing.assert_allclose(f.grad.numpy(), transfer.T @ seeds, atol=6e-6)
                        grad = p.grad.numpy().copy()
                        eps = 1e-4
                        diff = _matrix(positions + eps * tangent, lut, count, bg, mode)
                        diff -= _matrix(positions - eps * tangent, lut, count, bg, mode)
                        self.assertAlmostEqual(
                            np.sum(grad * tangent), np.sum((diff @ host) * seeds) / (2 * eps), delta=3e-5
                        )
                        p.grad.zero_()
                        with wp.Tape() as tape:
                            deposited = sv.deposit_features(source, p, s, mode=mode)
                        tape.backward(grads={deposited: f})
                        np.testing.assert_allclose(deposited.numpy(), transfer.T @ seeds, atol=6e-6)
                        np.testing.assert_allclose(s.grad.numpy(), transfer @ host, atol=6e-6)
                        np.testing.assert_allclose(p.grad.numpy(), grad, atol=2e-5)

    def test_bezier_gain_and_lattice_boundary(self):
        for device in wp.get_devices():
            grid = sv.build_from_voxels(wp.array([[2**31 - 1, 0, 0]], wp.vec3i, device=device))
            points = wp.array([[2**31, 0, 0], [float("inf"), 0, 0]], wp.vec3, device=device)
            data = wp.ones((1, 1), dtype=float, device=device)
            out = sv.sample_features(grid, points, data, mode="bezier")
            np.testing.assert_allclose(out.numpy()[:, 0], [0.25 * 1.5 * 1.5, 0])
            view = sv.index_map(grid, 0)
            padded = wp.array([[1], [100]], float, device=device)
            np.testing.assert_allclose(sv.sample_features(view, points, padded, mode="bezier").numpy(), 8)

    def test_nearest_corner_masks_and_ties(self):
        bases = np.column_stack((8 * (np.arange(256) - 128) - 1, -np.ones(256, int), -np.ones(256, int)))
        points = []
        voxels = []
        expected = []
        for mask, base in enumerate(bases):
            active = _CORNERS[(mask & (1 << np.arange(8))) != 0] + base
            voxels.extend(active)
            for frac in ([0.5, 0.5, 0.5], [0.125, 0.625, 0.75]):
                center = base + frac
                points.append(center)
                if len(active):
                    q = min(active, key=lambda node: np.linalg.norm(node - center))
                    expected.append([*q, 1])
                else:
                    expected.append([0, 0, 0, 0])
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_from_voxels(wp.array(voxels, wp.vec3i, device=device), layout)
                xyz = sv.active_voxels(grid).numpy()
                features = wp.array(np.column_stack((xyz, np.ones(len(xyz)))), float, device=device)
                q = wp.array(points, wp.vec3, device=device)
                out = sv.sample_features(grid, q, features, mode="nearest")
                np.testing.assert_array_equal(out.numpy(), expected)

    def test_nearest_boundary_padding_and_background_alias(self):
        bounds = [-(2**31), 2**31 - 128, 2**31]
        voxels = [(bounds[0], 0, 0), (bounds[1], 0, 0), (2**31 - 1, 0, 0)]
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_from_voxels(wp.array(voxels, wp.vec3i, device=device), layout)
                xyz = sv.active_voxels(grid).numpy()
                rows = np.array([0 if x == bounds[0] else 1 for x in xyz[:, 0]], np.int32)
                view = sv.index_map(grid, 1, wp.array(rows, device=device))
                points = wp.array([(x, 0, 0) for x in (*bounds, np.inf, np.nan, -3e30)], wp.vec3, device=device)
                for source, field, expected in (
                    (grid, 10 + rows[:, None], [10, 11, 0, 0, 0, 0]),
                    (view, [[10], [11]], [10, 11, 11, 11, 11, 11]),
                ):
                    f = wp.array(field, float, device=device)
                    out = sv.sample_features(source, points, f, mode="nearest")
                    np.testing.assert_array_equal(out.numpy()[:, 0], expected)
                masses = wp.ones((len(points), 1), float, device=device)
                deposited = sv.deposit_features(view, points, masses, mode="nearest")
                np.testing.assert_array_equal(deposited.numpy()[:, 0], [1, 5])


def _differentiate(function, points, h=2.0**-15):
    axes = np.eye(3) * h
    return np.stack([(function(points + step) - function(points - step)) / (2 * h) for step in axes], axis=-1)


def _loss(q, matrix, features, seeds, grad_seeds):
    value_loss = np.sum((matrix(q) @ features) * seeds, axis=1)
    slopes = np.einsum("prx,rc->pcx", _differentiate(matrix, q), features)
    return value_loss + np.sum(slopes * grad_seeds, axis=(1, 2))


class TestFeatureGradients(unittest.TestCase):
    def test_jacobian_and_losses_on_it(self):
        rng = np.random.default_rng(728)
        xyz = np.indices((4, 4, 4)).reshape(3, -1).T - [9, 1, 2]
        coords = xyz[np.sum(xyz, axis=1) % 4 != 0]
        points = np.array([[-8.75, -0.3, -0.7], [-7.18, 0.65, 0.21], [-6.33, 0.1, 0.01], [2.3, 0.1, 0.3]], "f")
        seeds = rng.standard_normal((len(points), 2)).astype("f")
        grad_seeds = rng.standard_normal((len(points), 2, 3)).astype("f")
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_from_voxels(wp.array(coords, wp.vec3i, device=device), layout)
                order = sv.active_voxels(grid).numpy()
                alias = np.arange(len(order), dtype=np.int32) % 6
                view = sv.index_map(grid, 3, wp.array(alias, device=device))
                for source, rows, bg in ((grid, np.arange(len(order)), -1), (view, alias, 3)):
                    lut = dict(zip(map(tuple, order), rows, strict=True))
                    count = max(rows) + 1
                    feats = rng.standard_normal((count, 2)).astype("f")
                    for mode in ("nearest", "linear", "bezier"):
                        with self.subTest(device=device, layout=layout, mode=mode, background=bg):
                            matrix = partial(_matrix, lookup=lut, count=count, background=bg, mode=mode)
                            objective = partial(
                                _loss, matrix=matrix, features=feats, seeds=seeds, grad_seeds=grad_seeds
                            )

                            q = wp.array(points, wp.vec3, device=device, requires_grad=True)
                            f = wp.array(feats, device=device, requires_grad=True)
                            with wp.Tape() as tape:
                                values, slopes = sv.sample_features_with_grad(source, q, f, mode=mode)
                            tape.backward(
                                grads={
                                    values: wp.array(seeds, device=device),
                                    slopes: wp.array(grad_seeds, wp.vec3, device=device),
                                }
                            )
                            m = matrix(points.astype(float))
                            dm = _differentiate(matrix, points.astype(float))
                            np.testing.assert_allclose(values.numpy(), m @ feats, atol=4e-6)
                            np.testing.assert_allclose(slopes.numpy(), np.einsum("prx,rc->pcx", dm, feats), atol=7e-6)
                            df = m.T @ seeds + np.einsum("prx,pcx->rc", dm, grad_seeds)
                            np.testing.assert_allclose(f.grad.numpy(), df, atol=5e-6)
                            dq = _differentiate(objective, points.astype(float), h=2.0**-10)
                            np.testing.assert_allclose(q.grad.numpy(), dq, atol=1.5e-5, rtol=4e-6)

    def test_knots_lattice_limits_and_empty(self):
        for device in wp.get_devices():
            points = wp.array([[0, 0, 0], [2**31, 0, 0], [-np.inf, 0, 0], [np.nan, 0, 0]], wp.vec3, device=device)
            grid = sv.build_from_voxels(
                wp.array([[-1, 0, 0], [0, 0, 0], [1, 0, 0], [2**31 - 1, 0, 0]], wp.vec3i, device=device)
            )
            x = sv.active_voxels(grid).numpy()[:, 0]
            values = wp.array(
                np.select([x < 0, x == 0, x == 1], [12, 2, 5], default=3).astype("f")[:, None], device=device
            )
            y, g = sv.sample_features_with_grad(grid, points, values)
            np.testing.assert_array_equal(y.numpy()[:, 0], [2, 0, 0, 0])
            np.testing.assert_array_equal(g.numpy()[:, 0], [[3, -2, -2], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
            y, g = sv.sample_features_with_grad(grid, points, values, mode="bezier")
            self.assertEqual(y.numpy()[1, 0], 3 * 0.25 * 1.5**2)
            np.testing.assert_array_equal(g.numpy()[1:, 0], [[-3 * 1.5**2, 0, 0], [0, 0, 0], [0, 0, 0]])
            view = sv.index_map(grid, 0)
            empty = wp.empty(0, wp.vec3, device=device)
            feature = wp.ones((4, 2), float, device=device)
            for q in (points[2:], empty):
                y, g = sv.sample_features_with_grad(view, q, feature, mode="bezier")
                self.assertEqual(g.shape, (len(q), 2))
                np.testing.assert_array_equal(y.numpy(), 8)
                np.testing.assert_array_equal(g.numpy(), 0)
