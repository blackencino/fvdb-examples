# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _ranks(grid: sv.Grid, coords: wp.array[wp.vec3i], ranks: wp.array[int]):
    i = wp.tid()
    ranks[i] = sv.voxel_index(grid, coords[i])


def _make(coords, mask, layout, device):
    leaves = wp.array(coords, dtype=wp.vec3i, device=device)
    if mask is None:
        return sv.build_blocks(leaves, layout)
    return sv.build_grid(leaves, wp.array(mask.flatten(), dtype=bool, device=device), layout)


def _points(leaves, mask):
    local = np.indices((8, 8, 8), dtype=np.int32).reshape(3, -1).T
    pts = np.asarray(leaves, dtype=np.int32)[:, None] * 8 + local
    return pts[mask] if mask is not None else pts.reshape(-1, 3)


def _check_ranks(case, grid, expected):
    actual = sv.active_voxels(grid)
    np.testing.assert_array_equal(actual.numpy(), np.asarray(expected, dtype=np.int32).reshape(-1, 3))
    case.assertEqual(grid.active_count, len(expected))
    if len(actual):
        ranks = wp.empty(len(actual), dtype=int, device=actual.device)
        wp.launch(_ranks, len(actual), [grid, actual, ranks], device=actual.device)
        np.testing.assert_array_equal(ranks.numpy(), np.arange(len(actual)))


class TestTopology(unittest.TestCase):
    def test_active_bounds(self):
        limit = 2**28
        leaves = np.array(
            [[-limit, 2, 3], [4, limit - 1, -3], [0, -2, -limit], [5, 3, limit - 1], [limit - 1, -limit, 4]],
            np.int32,
        )
        flags = np.zeros((len(leaves), 512), bool)
        flags[np.arange(5), [0, 63, 32, 7, 455]] = True
        middle = flags.copy()
        middle[[0, -1]] = False
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                empty = sv.build_blocks(wp.empty(0, wp.vec3i, device=device), layout)
                np.testing.assert_array_equal(sv.active_bounds(empty).numpy(), np.zeros((2, 3), int))
                for mask in (None, flags, middle, np.zeros_like(flags)):
                    with self.subTest(device=str(device), layout=layout, active=None if mask is None else mask.sum()):
                        grid = _make(leaves, mask, layout, device)
                        points = _points(leaves, mask)
                        expected = [points.min(0), points.max(0)] if len(points) else np.zeros((2, 3), int)
                        result = sv.active_bounds(grid)
                        self.assertEqual((result.dtype, result.shape, result.device), (wp.vec3i, (2,), device))
                        np.testing.assert_array_equal(result.numpy(), expected)
                        np.testing.assert_array_equal(list(grid.directory.leaf_min), leaves.min(0))
                        np.testing.assert_array_equal(list(grid.directory.leaf_max), leaves.max(0))

    def test_active_bounds_within_a_leaf(self):
        # Exercise all bit positions, row offsets, half-word rows and x slabs.
        leaves = np.array([[-7, 11, -3], [0, 0, 0]], np.int32)
        rng = np.random.default_rng(698)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                for i in range(8):
                    mask = np.zeros((2, 8, 8, 8), bool)
                    mask[0, i, (3 * i) % 8, 7 - i] = True
                    if i % 2:
                        mask[0, 2:5, 1:7, 3:6] = rng.random((3, 6, 3)) < 0.08
                    mask = mask.reshape(2, 512)
                    points = _points(leaves, mask)
                    result = sv.active_bounds(_make(leaves, mask, layout, device))
                    np.testing.assert_array_equal(result.numpy(), [points.min(0), points.max(0)])

    def test_dense_masked_algebra(self):
        left = np.array([[-512, 0, 0], [0, -1, 1], [0, 0, 0], [-17, 3, 5]], dtype=np.int32)
        right = np.array([[0, 0, 0], [-512, 0, 0], [512, 4, 0], [0, -1, 1]], dtype=np.int32)
        rng = np.random.default_rng(748)
        amask = rng.random((len(left), 512)) < 0.18
        bmask = rng.random((len(right), 512)) < 0.24
        amask[1] = False  # B can supply activity in A's otherwise empty leaf.
        bmask[-2] = True
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                for mask_a, mask_b in ((amask, bmask), (None, bmask), (amask, None)):
                    with self.subTest(device=str(device), layout=layout, dense=(mask_a is None, mask_b is None)):
                        a = _make(left, mask_a, layout, device)
                        b = _make(right, mask_b, "hash" if layout == "tree" else "tree", device)
                        lhs = _points(left, mask_a)
                        rhs = _points(right, mask_b)
                        _check_ranks(self, a, lhs)
                        _check_ranks(self, b, rhs)
                        sx, sy = set(map(tuple, lhs)), set(map(tuple, rhs))
                        leaves = list(dict.fromkeys(map(tuple, np.concatenate((left, right)))))
                        order = {c: i for i, c in enumerate(leaves)}
                        for op, expected in (("union", sx | sy), ("intersection", sx & sy), ("difference", sx - sy)):
                            result = sv.combine_topology(a, b, op)
                            coords = sorted(expected, key=lambda p: (order[tuple(v // 8 for v in p)], p))
                            _check_ranks(self, result, coords)
                            self.assertEqual(result.directory.tree, a.directory.tree)
                            self.assertEqual(len(result.leaf_coords), len({tuple(v // 8 for v in p) for p in expected}))

    def test_pruning_and_inclusive_clipping(self):
        limit = 2**28
        coords = np.array([[limit - 1] * 3, [0, 0, 0], [-1, -1, -1], [-limit] * 3], np.int32)
        rng = np.random.default_rng(153)
        sparse = rng.random((len(coords), 512)) < 0.32
        sparse[:, [0, 31, 32, 255, 511]] = True
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                for mask in (None, sparse):
                    with self.subTest(device=str(device), layout=layout, dense=mask is None):
                        grid = _make(coords, mask, layout, device)
                        p = _points(coords, mask)
                        bits = rng.random(2 * len(p)) > 0.45
                        # Keep data is deliberately strided, as when selecting an external feature column.
                        keep = wp.array(bits, device=device)[::2]
                        _check_ranks(self, sv.prune_topology(grid, keep), p[bits[::2]])
                        for low, high in (
                            ((-(2**31),) * 3, (-(2**31) + 4,) * 3),
                            ((2**31 - 5,) * 3, (2**31 - 1,) * 3),
                            ((-5, -7, -3), (4, 6, 5)),
                            ((0, 0, 0), (0, 0, 0)),
                            ((0, 2, 0), (1, 1, 1)),
                        ):
                            inside = np.all((p >= low) & (p <= high), axis=1)
                            clipped = sv.clip_topology(grid, low, high)
                            _check_ranks(self, clipped, p[inside])
                            self.assertEqual(clipped.directory.tree, grid.directory.tree)

    def test_empty_and_fully_active(self):
        for device in wp.get_devices():
            coords = wp.array([[0, 0, 0]], dtype=wp.vec3i, device=device)
            empty = sv.build_blocks(wp.empty(0, dtype=wp.vec3i, device=device), "hash")
            off = sv.build_grid(coords, wp.zeros(512, dtype=bool, device=device))
            full = sv.build_blocks(coords)
            for a in (empty, off):
                for b in (empty, off):
                    for op in ("union", "intersection", "difference"):
                        out = sv.combine_topology(a, b, op)
                        _check_ranks(self, out, [])
                        self.assertEqual(len(out.leaf_coords), 0)
                for out in (sv.combine_topology(a, full, "union"), sv.combine_topology(full, a, "difference")):
                    self.assertEqual(len(out.masks), 0)
                    self.assertEqual(out.active_count, 512)
                    _check_ranks(self, out, _points([[0, 0, 0]], None))
                _check_ranks(self, sv.prune_topology(a, wp.empty(0, dtype=bool, device=device)), [])

    def test_validation(self):
        grid = sv.build_blocks(wp.zeros(1, dtype=wp.vec3i, device="cpu"), "hash")
        with self.assertRaisesRegex(ValueError, "one entry"):
            sv.prune_topology(grid, wp.zeros(511, dtype=bool, device="cpu"))
        with self.assertRaisesRegex(ValueError, "bool"):
            sv.prune_topology(grid, wp.zeros(512, dtype=int, device="cpu"))
        with self.assertRaisesRegex(ValueError, "operation"):
            sv.combine_topology(grid, grid, "xor")
        for bounds in ((0, 0, 2**31), (0.2, 0.0, 0.0), [0, 1]):
            with self.assertRaisesRegex(ValueError, "coordinates"):
                sv.clip_topology(grid, bounds, (1, 1, 1))
        if wp.is_cuda_available():
            other = sv.build_blocks(wp.empty(0, wp.vec3i, device="cuda:0"))
            with self.assertRaisesRegex(ValueError, "same device"):
                sv.combine_topology(grid, other, "union")


class TestBoxConstruction(unittest.TestCase):
    def test_masks_leaf_order_and_signed_bounds(self):
        rng = np.random.default_rng(913)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                for origin, dims in (
                    ((-13, 3, -9), (19, 12, 15)),
                    ((2**31 - 13, -(2**31), -8), (13, 3, 17)),
                    ((-(2**31), 2**31 - 1, 0), (1, 1, 1)),
                ):
                    lo = np.array(origin, np.int64)
                    hi = lo + dims - 1
                    selected = rng.random(dims) < 0.14
                    selected[tuple(slice(7, 16) for _ in range(3))] = False
                    selected.flat[0] = True
                    # A stepped, transposed XYZ view has nontrivial byte strides on all three axes.
                    backing = np.zeros(tuple(2 * x for x in dims[::-1]), bool)
                    backing[1::2, ::2, 1::2] = selected.T
                    mask = wp.array(backing, device=device)[1::2, ::2, 1::2].transpose((2, 1, 0))
                    for supplied in (False, True):
                        with self.subTest(device=str(device), layout=layout, lower=tuple(lo), masked=supplied):
                            g = sv.build_box(lo, hi, layout=layout, mask=mask if supplied else None, device=device)
                            xyz = np.argwhere(selected if supplied else np.ones(dims, bool)) + lo
                            parents, local = xyz >> 3, xyz & 7
                            order = np.lexsort(tuple(np.column_stack((parents, local)).T[::-1]))
                            ref = xyz[order].astype(np.int32)
                            np.testing.assert_array_equal(sv.active_voxels(g).numpy(), ref)
                            np.testing.assert_array_equal(g.leaf_coords.numpy(), np.unique(parents, axis=0))
                            coords = wp.array(ref, wp.vec3i, device=device)
                            ranks = wp.empty(len(coords), int, device=device)
                            wp.launch(_ranks, len(coords), [g, coords], [ranks], device=device)
                            np.testing.assert_array_equal(ranks.numpy(), np.arange(len(ref)))

    def test_dense_empty_and_validation(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                g = sv.build_box((-16, 0, 8), (-1, 7, 23), layout=layout, device=device)
                self.assertEqual(g.active_count, 2048)
                self.assertEqual(len(g.masks), 0)
                mask = wp.zeros((9, 8, 7), bool, device=device)
                empty = sv.build_box((0, 0, 0), (8, 7, 6), mask=mask, layout=layout)
                self.assertEqual(len(empty.leaf_coords), 0)
                self.assertEqual(empty.leaf_coords.device, device)
                inverse = sv.build_box(
                    (0, 4, -2), (7, 2, 0), mask=wp.empty((8, 0, 3), bool, device=device), layout=layout
                )
                self.assertEqual(inverse.active_count, 0)
        for lo, hi in (((-(2**31) - 1, 0, 0), (0, 0, 0)), ((0, 0, 0), (2**31, 0, 0)), ((0, 0.5, 0), (1, 1, 1))):
            with self.assertRaises(ValueError):
                sv.build_box(lo, hi, device="cpu")
        with self.assertRaisesRegex(ValueError, "signed 32-bit"):
            sv.build_box((-(2**31),) * 3, (2**31 - 1,) * 3, device="cpu")
        for bad in (wp.zeros((4, 3, 3), bool, device="cpu"), wp.zeros((3, 3, 3), int, device="cpu")):
            with self.assertRaisesRegex(ValueError, "bool XYZ"):
                sv.build_box((0, 0, 0), (2, 2, 2), mask=bad)
        with self.assertRaisesRegex(ValueError, "layout"):
            sv.build_box((2, 2, 2), (0, 0, 0), layout="other", device="cpu")
        if wp.is_cuda_available():
            with self.assertRaisesRegex(ValueError, "output device"):
                sv.build_box((0, 0, 0), (0, 0, 0), mask=wp.ones((1, 1, 1), bool, device="cpu"), device="cuda:0")
