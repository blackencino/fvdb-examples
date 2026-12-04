# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest
from typing import Any

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _intervals(grid: sv.Grid, offsets: wp.array[int], voxels: wp.array[wp.vec3i], out: wp.array[wp.vec2i]):
    i = wp.tid()
    out[i] = sv.point_range(grid, offsets, voxels[i])


@wp.kernel
def _decode(grid: sv.Grid, offsets: wp.array[int], ids: wp.array[int], packed: wp.array[Any], out: wp.array[wp.vec3d]):
    rank = wp.tid()
    slot = sv.address_from_rank(grid, rank)
    voxel = sv.slot_coord(grid.leaf_coords[slot >> 9], slot)
    for i in range(offsets[rank], offsets[rank + 1]):
        idx = ids[i]
        out[idx] = sv.decode_point_offset(voxel, packed[idx])


def _ranges(grid, offsets, points):
    device = grid.leaf_coords.device
    queries = wp.array(points, wp.vec3i, device=device)
    out = wp.empty(len(queries), wp.vec2i, device=device)
    wp.launch(_intervals, len(queries), [grid, offsets, queries], [out], device=device)
    return out.numpy()


def _round(values):
    base = np.floor(values)
    return (base + (values - base >= 0.5)).astype(np.int32)


class TestPointBins(unittest.TestCase):
    def test_stable_assignments(self):
        for device in wp.get_devices():
            for scalar, dtype in ((np.float32, wp.vec3f), (np.float64, wp.vec3d)):
                # The predecessor of +0.5 and the odd integer above 2**23 both
                # expose a loss of precision in the naive floor(x + 0.5) rule.
                x = np.array([-4096.5, -128.5, -8.5, -1.5, -0.5, 0.5, 1.5, 7.5, 127.5, 4095.5, 8388609], dtype=scalar)
                x = np.concatenate([np.nextafter(x, scalar(-np.inf)), x, np.nextafter(x, scalar(np.inf)), x[:7]])
                p = np.column_stack([x, np.full_like(x, -1.5), np.full_like(x, 0.5)])
                cells = _round(p.astype(np.float64))
                # Non-contiguous arrays still report the IDs of the logical input.
                source = wp.array(np.repeat(p, 2, axis=0), dtype=dtype, device=device)[::2]
                for layout in ("tree", "hash"):
                    with self.subTest(device=str(device), layout=layout, dtype=dtype):
                        grid, offsets, ids = sv.bin_points(source, layout=layout)
                        keys = sv.active_voxels(grid).numpy()
                        self.assertEqual(set(map(tuple, keys)), set(map(tuple, cells)))
                        order = ids.numpy()
                        prefix = offsets.numpy()
                        self.assertEqual((prefix[0], prefix[-1]), (0, len(p)))
                        np.testing.assert_array_equal(np.sort(order), np.arange(len(p)))
                        query_intervals = _ranges(grid, offsets, np.concatenate([keys, [[123, 5, 0]]]))
                        np.testing.assert_array_equal(query_intervals[:-1, 0], prefix[:-1])
                        np.testing.assert_array_equal(query_intervals[:-1, 1], prefix[1:])
                        np.testing.assert_array_equal(query_intervals[-1], (0, 0))
                        for key, (lo, hi) in zip(keys, query_intervals[:-1], strict=True):
                            np.testing.assert_array_equal(order[lo:hi], np.flatnonzero((cells == key).all(axis=1)))

    def test_packed_point_offsets(self):
        rng = np.random.default_rng(743)
        values = rng.uniform(-180.0, 180.0, (512, 3))
        faces = np.array([-(2**31) - 0.5, -2.5, -0.5, 0.0, 0.5, 1.5, 2**31 - 1.5])
        limits = np.concatenate([faces, np.nextafter(faces[1:], -np.inf), np.nextafter(faces, np.inf)])
        values = np.vstack([values, np.column_stack([limits, -limits * 0.5, limits * 0.25]), values[:17]])
        anchors = _round(values)
        for device in wp.get_devices():
            points = wp.array(np.repeat(values, 2, axis=0), wp.vec3d, device=device)[::2]
            for bits, dtype in ((8, wp.vec3ub), (16, wp.vec3us)):
                packed = sv.quantize_point_offsets(points, bits=bits)
                self.assertIs(packed.dtype, dtype)
                levels = 2**bits
                expected = np.floor(np.ldexp(values - anchors, bits)).astype(np.int32) + levels // 2
                np.testing.assert_array_equal(packed.numpy(), expected)
                for layout in ("tree", "hash"):
                    grid, offsets, ids = sv.bin_points(points, layout=layout)
                    decoded = wp.empty(len(points), wp.vec3d, device=device)
                    wp.launch(_decode, grid.active_count, [grid, offsets, ids, packed, decoded], device=device)
                    actual = decoded.numpy()
                    np.testing.assert_array_equal(actual, anchors + ((expected + 0.5) / levels - 0.5))
                    np.testing.assert_array_equal(_round(actual), anchors)
                    self.assertLessEqual(np.max(np.abs(actual - values)), 0.5 / levels)
                empty = sv.quantize_point_offsets(wp.empty(0, wp.vec3f, device=device), bits=bits)
                self.assertEqual((len(empty), empty.dtype), (0, dtype))
            with self.assertRaisesRegex(ValueError, "finite"):
                sv.quantize_point_offsets(wp.array([[np.nan, 0.0, 0.0]], wp.vec3d, device=device))
            with self.assertRaisesRegex(ValueError, "bits"):
                sv.quantize_point_offsets(points, bits=4)

    def test_dense_coincident_points(self):
        # The NanoVDB Point leaf uses uint16 local offsets. Our rank offsets
        # remain valid past that limit, including a run longer than 65,535.
        for device in wp.get_devices():
            source = wp.zeros(65537, wp.vec3i, device=device)
            grid, offsets, ids = sv.bin_points(source, layout="hash")
            self.assertEqual(grid.active_count, 1)
            np.testing.assert_array_equal(offsets.numpy(), [0, len(source)])
            np.testing.assert_array_equal(ids.numpy(), np.arange(len(source)))

    def test_scatter_roundtrip(self):
        keys = np.array([[-(2**31), 0, 3], [-9, 4, 8], [0, 0, 0], [127, 13, -48], [2**31 - 1, -33, 4096]], np.int32)
        reference = {}
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                # Vary construction order as well as device/layout.
                source = keys[::-1] if layout == "hash" else keys
                grid = sv.build_from_voxels(wp.array(source.copy(), wp.vec3i, device=device), layout)
                voxels = sv.active_voxels(grid).numpy()
                repeated = sv.scatter_points(grid, 32, seed=-27)
                positions = repeated.numpy().reshape(len(voxels), 32, 3)
                for p, samples in zip(voxels, positions, strict=True):
                    key = tuple(p)
                    if key in reference:
                        np.testing.assert_array_equal(samples, reference[key])
                    else:
                        reference[key] = samples
                    local = samples - p
                    self.assertTrue(((local >= -0.5) & (local < 0.5)).all())
                    self.assertGreater(np.min(np.std(local, axis=0)), 0.1)
                binned, offsets, ids = sv.bin_points(repeated, layout=layout)
                self.assertEqual(binned.active_count, len(voxels))
                order = ids.numpy()
                for rank, (lo, hi) in enumerate(_ranges(binned, offsets, voxels)):
                    np.testing.assert_array_equal(order[lo:hi], np.arange(rank * 32, (rank + 1) * 32))
                self.assertFalse(np.array_equal(sv.scatter_points(grid, 32, seed=28).numpy(), repeated.numpy()))

    def test_empty_and_limits(self):
        for device in wp.get_devices():
            for dtype in (wp.vec3f, wp.vec3d, wp.vec3i):
                grid, offsets, ids = sv.bin_points(wp.empty(0, dtype, device=device))
                self.assertEqual(grid.active_count, 0)
                np.testing.assert_array_equal(offsets.numpy(), [0])
                self.assertEqual(len(ids), 0)
                self.assertEqual(len(sv.scatter_points(grid, 9)), 0)
            near = np.array([[-(2**31) - 0.5, 0.0, 0.0], [2**31 - 0.5000005, 0.0, 0.0]])
            grid = sv.bin_points(wp.array(near, wp.vec3d, device=device), layout="hash")[0]
            self.assertEqual(set(sv.active_voxels(grid).numpy()[:, 0]), {-(2**31), 2**31 - 1})
            for x in (np.nan, np.inf, -np.inf, np.nextafter(-(2**31) - 0.5, -np.inf), 2**31 - 0.5):
                with self.assertRaises(ValueError):
                    sv.bin_points(wp.array([[x, 0, 0]], wp.vec3d, device=device))
            for count in (-1, 0, 2**31 - 1):
                with self.assertRaises(ValueError):
                    sv.scatter_points(grid, count)
            with self.assertRaises(ValueError):
                sv.scatter_points(grid, seed=2**31)
            with self.assertRaises(ValueError):
                sv.bin_points(wp.zeros(2, float, device=device))

    def test_interpolation_support_sets_and_transfer(self):
        # A negative face, duplicate centers and both int32 coordinate bounds.
        p = np.array([[-8.25, 0.5, 1], [-0.5, -0.5, -0.5], [0, 0, 0], [0, 0, 0], [-(2**31), 0, 0], [2**31 - 1, 0, 0]])
        lim = np.iinfo(np.int32)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                array = wp.array(np.repeat(p, 2, axis=0), wp.vec3d, device=device)[::2]
                for support in ("voxel", "linear", "bezier"):
                    grid = sv.build_from_points(array, layout=layout, support=support)
                    anchors = np.floor(p if support == "linear" else p + 0.5).astype(np.int64)
                    offsets = {"voxel": (0,), "linear": (0, 1), "bezier": (-1, 0, 1)}[support]
                    expected = {
                        tuple(q)
                        for c in anchors
                        for q in c + np.stack(np.meshgrid(offsets, offsets, offsets), axis=-1).reshape(-1, 3)
                        if (lim.min <= q).all() and (q <= lim.max).all()
                    }
                    self.assertEqual(set(map(tuple, sv.active_voxels(grid).numpy())), expected)
                    self.assertEqual(
                        sv.build_from_points(wp.empty(0, wp.vec3i, device=device), support=support).active_count, 0
                    )
                    if support != "voxel":
                        xyz = wp.array(p[:4], wp.vec3, device=device)
                        values = wp.ones((grid.active_count, 2), float, device=device)
                        np.testing.assert_allclose(
                            sv.sample_features(grid, xyz, values, mode=support).numpy(),
                            8.0 if support == "bezier" else 1.0,
                        )
                with self.assertRaisesRegex(ValueError, "support"):
                    sv.build_from_points(array, support="unknown")
                with self.assertRaisesRegex(ValueError, "finite"):
                    sv.build_from_points(wp.array([[np.inf, 0, 0]], wp.vec3d, device=device), support="linear")
