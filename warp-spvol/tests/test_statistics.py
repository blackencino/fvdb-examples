# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _loss(stats: wp.array[sv.FieldStatistics], out: wp.array[wp.float64]):
    s = stats[0]
    out[0] = s.mean + wp.float64(0.125) * s.variance + wp.float64(2.0 * s.minimum - 3.0 * s.maximum)


@wp.kernel
def _leaf_loss(stats: wp.array[sv.FieldStatistics], out: wp.array[wp.float64]):
    i = wp.tid()
    s = stats[i]
    wp.atomic_add(out, 0, wp.float64(i + 1) * (s.mean + s.variance + wp.float64(s.minimum - s.maximum)))


@wp.kernel
def _node_loss(stats: wp.array[sv.FieldStatistics], out: wp.array[wp.float64]):
    s = stats[wp.tid()]
    wp.atomic_add(out, 0, s.mean + wp.float64(0.25) * s.variance + wp.float64(s.minimum) - wp.float64(2.0 * s.maximum))


class TestStatistics(unittest.TestCase):
    def test_aligned_parents_and_storage_order_adjoints(self):
        rng = np.random.default_rng(498)
        main = np.indices((9, 6, 5)).reshape(3, -1).T - 16
        extra = [[-16, 0, -8], [0, 0, 0], [511, -1, 0], [512, -1, 0], [-(2**28), 7, 1], [2**28 - 1, 0, 0]]
        leaves = np.asarray([*main, *extra], dtype=np.int32)
        rng.shuffle(leaves)
        mask = rng.random((len(leaves), 512)) < 0.07
        mask[leaves[:, 0] >= 512] = False
        values = rng.integers(-7, 8, size=mask.shape).astype(np.float32)
        # Sharing a perturbation at equal values keeps the directional derivative unique.
        direction = rng.integers(-4, 5, size=15).astype(np.float32)[values.astype(int) + 7] * 0.25
        values[~mask] = np.nan
        local = np.indices((8, 8, 8)).reshape(3, -1).T
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                g = sv.build_grid(
                    wp.array(leaves, wp.vec3i, device=device), wp.array(mask.ravel(), device=device), layout
                )
                for level, shift in (("lower", 4), ("upper", 9)):
                    with self.subTest(device=str(device), layout=layout, level=level):
                        data = wp.array(values.ravel(), device=device, requires_grad=True)
                        field = sv.value_field(
                            g,
                            data,
                            3,
                            tile_origin=(-7, -7, -7),
                            tile_shape=(1, 1, 1),
                            tile_signs=wp.array([-1], wp.int8, device=device),
                        )
                        loss = wp.zeros(1, wp.float64, device=device, requires_grad=True)
                        with wp.Tape() as tape:
                            coords, stats = sv.node_statistics(field, level)
                            wp.launch(_node_loss, len(stats), [stats, loss], device=device)
                        parents = leaves >> shift
                        np.testing.assert_array_equal(np.unique(coords.numpy(), axis=0), np.unique(parents, axis=0))
                        self.assertEqual(len(np.unique(parents, axis=0)), len(coords))
                        expected_grad = np.zeros_like(values)
                        for node, s in zip(coords.numpy(), stats.numpy(), strict=True):
                            rows, slots = np.nonzero(np.all(parents == node, axis=1)[:, None] & mask)
                            f = values[rows, slots].astype(float)
                            self.assertEqual(s["count"], len(f))
                            if len(f):
                                xyz = 8 * leaves[rows].astype(np.int64) + local[slots]
                                np.testing.assert_array_equal(s["bbox_min"], xyz.min(0))
                                np.testing.assert_array_equal(s["bbox_max"], xyz.max(0))
                                np.testing.assert_allclose(
                                    [s["minimum"], s["maximum"], s["mean"], s["variance"]],
                                    [f.min(), f.max(), f.mean(), f.var()],
                                    rtol=1e-13,
                                    atol=1e-13,
                                )
                                grad = (1 + 0.5 * (f - f.mean())) / len(f)
                                grad[np.argmin(f)] += 1
                                grad[np.argmax(f)] -= 2
                                expected_grad[rows, slots] = grad
                            else:
                                np.testing.assert_array_equal(s["bbox_min"], (0, 0, 0))
                                np.testing.assert_array_equal(s["bbox_max"], (-1, -1, -1))
                                np.testing.assert_array_equal(
                                    [s["minimum"], s["maximum"], s["mean"], s["variance"]], [3, 3, 0, 0]
                                )
                        tape.backward(loss)
                        np.testing.assert_allclose(
                            data.grad.numpy().reshape(mask.shape), expected_grad, rtol=2e-6, atol=1e-8
                        )
                        perturbed = []
                        step = 1.0 / 128.0
                        for sign in (-1, 1):
                            delta = wp.array((values + sign * step * direction).ravel(), device=device)
                            _, records = sv.node_statistics(sv.value_field(g, delta, 3), level)
                            loss.zero_()
                            wp.launch(_node_loss, len(records), [records, loss], device=device)
                            perturbed.append(loss.numpy()[0])
                        finite_difference = (perturbed[1] - perturbed[0]) / (2 * step)
                        directional = np.sum(data.grad.numpy() * direction.ravel(), dtype=np.float64)
                        self.assertAlmostEqual(directional, finite_difference, delta=2e-6)

    def test_node_empty_and_nonfinite(self):
        for device in wp.get_devices():
            empty = sv.build_blocks(wp.empty(0, wp.vec3i, device=device))
            f = sv.value_field(empty, wp.empty(0, float, device=device))
            with self.assertRaises(ValueError):
                sv.node_statistics(f, "root")
            for level in ("lower", "upper"):
                coords, records = sv.node_statistics(f, level)
                self.assertEqual(len(coords), 0)
                self.assertEqual(len(records), 0)
                leaves = wp.array([[0, 0, 0], [1, 0, 0], [512, 0, 0]], wp.vec3i, device=device)
                grid = sv.build_blocks(leaves, "hash")
                data = np.arange(3 * 512, dtype=np.float32)
                data[700] = np.nan
                coords, records = sv.node_statistics(sv.value_field(grid, wp.array(data, device=device)), level)
                a, b = records.numpy()[np.argsort(coords.numpy()[:, 0])]
                self.assertEqual(a["count"], 1024)
                self.assertTrue(np.all(np.isnan([a["minimum"], a["maximum"], a["mean"], a["variance"]])))
                self.assertEqual(b["minimum"], 1024)
                self.assertEqual(b["maximum"], 1535)

    def test_masked_active_bounds_and_population(self):
        rng = np.random.default_rng(31)
        leaves = np.array([[17, 3, -1], [-268435456, 2, -7], [268435455, -4, 12], [3, 2, 1]], np.int32)
        local = np.indices((8, 8, 8), dtype=np.int32).reshape(3, -1).T
        points = (leaves[:, None, :] * 8 + local).reshape(-1, 3)
        mask = rng.random(len(points)) < 0.31
        mask[-512:] = False  # Allocated and entirely inactive, including its signed background.
        mask[512] = mask[1535] = True
        values = np.full(mask.shape, np.nan, np.float32)
        values[mask] = np.float32(2**24) + rng.integers(-3, 4, mask.sum(), dtype=np.int32) * 2
        ref = values[mask].astype(np.float64)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(layout=layout, device=str(device)):
                    grid = sv.build_grid(
                        wp.array(leaves, wp.vec3i, device=device), wp.array(mask, device=device), layout
                    )
                    field = sv.value_field(
                        grid,
                        wp.array(values, device=device),
                        -9000,
                        tile_signs=wp.array([-1], wp.int8, device=device),
                        tile_origin=(3, 2, 1),
                        tile_shape=(1, 1, 1),
                    )
                    stats = sv.field_statistics(field).numpy()[0]
                    self.assertEqual(stats["count"], len(ref))
                    np.testing.assert_array_equal(stats["bbox_min"], points[mask].min(axis=0))
                    np.testing.assert_array_equal(stats["bbox_max"], points[mask].max(axis=0))
                    self.assertEqual(stats["minimum"], ref.min())
                    self.assertEqual(stats["maximum"], ref.max())
                    self.assertAlmostEqual(stats["mean"], ref.mean(), delta=2e-7)
                    self.assertAlmostEqual(stats["variance"], ref.var(), delta=1e-7)

    def test_leaf_order_empty_records_and_adjoints(self):
        leaves = np.int32([[21, 1, -3], [-4, 2, 0], [-268435456, 0, 7], [0, 0, 0], [268435455, 9, -2]])
        mask = np.zeros((len(leaves), 512), bool)
        mask[0, [0, 15, 16, 255, 256, 511]] = True
        mask[2, 3] = True
        mask[3, [4, 48, 311, 373]] = True
        data = np.full(mask.shape, np.nan, np.float32)
        data[0, mask[0]] = [-1, -1, 2, 5, 5, 3]
        data[2, 3] = 7
        data[3, mask[3]] = [-7, 0, 1, 1]
        local = np.indices((8, 8, 8), dtype=np.int32).reshape(3, -1).T
        expected_grad = np.zeros_like(data)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_grid(
                    wp.array(leaves, wp.vec3i, device=device), wp.array(mask.ravel(), device=device), layout
                )
                values = wp.array(data.ravel(), device=device, requires_grad=True)
                field = sv.value_field(
                    grid,
                    values,
                    5,
                    tile_origin=(-4, 2, 0),
                    tile_shape=(1, 1, 1),
                    tile_signs=wp.array([-1], wp.int8, device=device),
                )
                loss = wp.zeros(1, wp.float64, device=device, requires_grad=True)
                with wp.Tape() as tape:
                    records = sv.field_statistics(field, per_leaf=True)
                    wp.launch(_leaf_loss, len(records), [records, loss], device=device)
                self.assertEqual(records.device, values.device)
                self.assertEqual(len(records), len(leaves))
                for i, r in enumerate(records.numpy()):
                    vals = data[i, mask[i]].astype(float)
                    self.assertEqual(r["count"], len(vals))
                    if len(vals):
                        coords = leaves[i] * 8 + local[mask[i]]
                        np.testing.assert_array_equal(r["bbox_min"], coords.min(axis=0))
                        np.testing.assert_array_equal(r["bbox_max"], coords.max(axis=0))
                        np.testing.assert_allclose(
                            [r["minimum"], r["maximum"], r["mean"], r["variance"]],
                            [vals.min(), vals.max(), vals.mean(), vals.var()],
                            atol=1e-12,
                        )
                        g = (1 + 2 * (vals - vals.mean())) / len(vals)
                        g[vals.argmin()] += 1
                        g[vals.argmax()] -= 1
                        expected_grad[i, mask[i]] = (i + 1) * g
                    else:
                        np.testing.assert_array_equal(r["bbox_min"], [0] * 3)
                        np.testing.assert_array_equal(r["bbox_max"], [-1] * 3)
                        np.testing.assert_array_equal(
                            [r["minimum"], r["maximum"], r["mean"], r["variance"]], [5, 5, 0, 0]
                        )
                tape.backward(loss)
                np.testing.assert_allclose(values.grad.numpy().reshape(data.shape), expected_grad, rtol=1e-6)
                damaged = data.copy()
                damaged[0, 256] = np.nan
                damaged[2, 3] = np.inf
                f = sv.value_field(grid, wp.array(damaged.ravel(), device=device), 5)
                isolated = sv.field_statistics(f, per_leaf=True).numpy()
                self.assertTrue(np.isnan(isolated[0]["minimum"]) and np.isnan(isolated[0]["maximum"]))
                self.assertTrue(np.isnan(isolated[0]["mean"]) and np.isnan(isolated[2]["variance"]))
                self.assertEqual(isolated[2]["maximum"], np.inf)
                self.assertEqual(isolated[3]["count"], 4)
                self.assertTrue(np.isfinite(isolated[3]["mean"]))
                for n in (0, 2):
                    empty = sv.build_grid(
                        wp.array(leaves[:n], wp.vec3i, device=device), wp.zeros(512 * n, bool, device=device), layout
                    )
                    f = sv.value_field(empty, wp.zeros(n * 512, float, device=device), 7)
                    records = sv.field_statistics(f, per_leaf=True).numpy()
                    self.assertEqual(len(records), n)
                    np.testing.assert_array_equal(records["maximum"], [7] * n)

    def test_empty_singleton_and_nonfinite(self):
        for device in wp.get_devices():
            for n in (0, 1):
                leaves = wp.zeros(n, wp.vec3i, device=device)
                grid = sv.build_grid(leaves, wp.zeros(n * 512, wp.bool, device=device))
                field = sv.value_field(grid, wp.full(n * 512, wp.nan, float, device=device), -7.0)
                stats = sv.field_statistics(field).numpy()[0]
                np.testing.assert_array_equal(stats["bbox_min"], [0, 0, 0])
                np.testing.assert_array_equal(stats["bbox_max"], [-1, -1, -1])
                self.assertEqual((stats["count"], stats["minimum"], stats["maximum"]), (0, -7.0, -7.0))
                self.assertEqual((stats["mean"], stats["variance"]), (0.0, 0.0))
            leaves = wp.zeros(1, wp.vec3i, device=device)
            mask = np.zeros(512, dtype=np.bool_)
            mask[31] = True
            grid = sv.build_grid(leaves, wp.array(mask, device=device))
            for v in (3.0, np.inf, -np.inf, np.nan):
                field = sv.value_field(grid, wp.full(512, v, float, device=device))
                stats = sv.field_statistics(field).numpy()[0]
                self.assertEqual(stats["count"], 1)
                np.testing.assert_equal([stats["minimum"], stats["maximum"]], [v, v])
                expected = [v, 0.0] if np.isfinite(v) else [np.nan, np.nan]
                np.testing.assert_equal([stats["mean"], stats["variance"]], expected)

    def test_dense_constant_and_full_range(self):
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.array([[-1, -1, -1]], wp.vec3i, device=device))
            max_float = float(np.finfo(np.float32).max)
            for data in (np.full(512, max_float, np.float32), np.tile([max_float, -max_float], 256).astype(np.float32)):
                stats = sv.field_statistics(sv.value_field(grid, wp.array(data, device=device))).numpy()[0]
                self.assertEqual(stats["count"], 512)
                np.testing.assert_array_equal(stats["bbox_min"], [-8, -8, -8])
                np.testing.assert_array_equal(stats["bbox_max"], [-1, -1, -1])
                # A tiny residual relative to the input scale is expected for an exact zero mean.
                self.assertAlmostEqual(
                    stats["mean"] / max_float, float(data.astype(np.float64).mean()) / max_float, delta=1e-14
                )
                np.testing.assert_allclose(stats["variance"], data.astype(np.float64).var(), rtol=1e-14)

    def test_moment_and_extremum_gradients(self):
        rng = np.random.default_rng(7)
        mask = rng.random(1536) < 0.20
        data = rng.uniform(-1, 1, len(mask)).astype(np.float32)
        data[np.flatnonzero(mask)[[0, 70]]] = -3.0
        data[np.flatnonzero(mask)[[-2, -1]]] = 4.0
        ref = data[mask].astype(np.float64)
        expected = np.zeros_like(data)
        expected[mask] = (1 + 0.25 * (ref - ref.mean())) / len(ref)
        expected[np.flatnonzero(mask)[np.argmin(ref)]] += 2
        expected[np.flatnonzero(mask)[np.argmax(ref)]] -= 3
        for device in wp.get_devices():
            leaves = wp.array([[0, 0, 0], [-1, 1, 0], [2, 0, 0]], wp.vec3i, device=device)
            grid = sv.build_grid(leaves, wp.array(mask, device=device))
            values = wp.array(data, device=device, requires_grad=True)
            field = sv.value_field(grid, values)
            loss = wp.empty(1, wp.float64, device=device, requires_grad=True)
            with wp.Tape() as tape:
                stats = sv.field_statistics(field)
                wp.launch(_loss, 1, [stats], [loss], device=device)
            tape.backward(loss=loss)
            np.testing.assert_allclose(values.grad.numpy(), expected, rtol=2e-5, atol=1e-8)

            direction = rng.normal(size=data.shape).astype(np.float32)
            # Move both tied minima and both tied maxima together. This directional derivative is unique.
            direction[data == -3] = 0.5
            direction[data == 4] = -0.75
            step = 0.001
            perturbed = []
            for sign in (-1, 1):
                field = sv.value_field(grid, wp.array(data + sign * step * direction, device=device))
                wp.launch(_loss, 1, [sv.field_statistics(field)], [loss], device=device)
                perturbed.append(loss.numpy()[0])
            estimate = (perturbed[1] - perturbed[0]) / (2 * step)
            self.assertAlmostEqual(float(expected @ direction), estimate, delta=8e-4)
