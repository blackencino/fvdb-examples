# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest import mock

import numpy as np
import warp as wp

from warp_spvol import (
    Grid,
    IndexMap,
    build_blocks,
    build_from_voxels,
    build_grid,
    index_map,
    probe_extent,
    rank_from_address,
    row_from_rank,
    voxel_index,
)


@wp.kernel
def _inspect(grid: Grid, points: wp.array[wp.vec3i], result: wp.array[wp.vec3i]):
    i = wp.tid()
    hit = probe_extent(grid, points[i])
    result[i] = wp.vec3i(voxel_index(grid, points[i]), hit[0], hit[1])


@wp.kernel
def _convert(view: IndexMap, offsets: wp.array[int], result: wp.array[wp.vec2i]):
    i = wp.tid()
    address = offsets[i]
    result[i] = wp.vec2i(rank_from_address(view.grid, address), row_from_rank(view, address))


def _probe(grid, xyz):
    device = grid.leaf_coords.device
    points = wp.array(xyz, dtype=wp.vec3i, device=device)
    out = wp.empty(len(points), wp.vec3i, device=device)
    wp.launch(_inspect, len(points), [grid, points], [out], device=device)
    return out.numpy()


class TestGrid(unittest.TestCase):
    def test_activity_levels_and_input_order(self):
        blocks = np.array([[-1, 0, 0], [0, 0, 0], [16, 0, 0], [512, 0, 0]], np.int32)
        slots = [0, 31, 32, 511, 512, 2047]
        flags = np.zeros(512 * len(blocks), bool)
        flags[slots] = True
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=str(device), layout=layout):
                    coords = wp.array(blocks, dtype=wp.vec3i, device=device)
                    grid = build_grid(coords, wp.array(flags, device=device), layout)
                    probes = _probe(grid, [[-8, 0, 0], [-8, 3, 7], [-8, 4, 0], [-1, 7, 7], [0, 0, 0], [4103, 7, 7]])
                    np.testing.assert_array_equal(probes[:, 0], range(len(slots)))
                    np.testing.assert_array_equal(probes[:, 1], slots)
                    np.testing.assert_array_equal(probes[:, 2], np.ones(len(slots)))
                    self.assertEqual(grid.active_count, len(slots))
                    misses = _probe(grid, [[0, 0, 1], [8, 0, 0], [256, 0, 0], [8192, 0, 0]])
                    np.testing.assert_array_equal(misses[:, 0], [-1] * 4)
                    np.testing.assert_array_equal(misses[:, 1], [513, -1, -1, -1])
                    np.testing.assert_array_equal(misses[:, 2], [1, 8, 128, 4096] if layout == "tree" else [1, 8, 8, 8])
                    grid = build_blocks(coords, layout)
                    self.assertEqual(grid.active_count, len(flags))
                    np.testing.assert_array_equal(_probe(grid, [[0, 0, 1], [-1, 7, 7]])[:, 0], [513, 511])

    def test_voxel_construction_duplicates_and_signed_limits(self):
        xyz = [[-2147483648, 4, 0], [0, -1, 0], [0, -1, 0], [2147483647, 0, 0]]
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=str(device), layout=layout):
                    grid = build_from_voxels(wp.array(xyz, dtype=wp.vec3i, device=device), layout)
                    self.assertEqual(grid.active_count, 3)
                    ranks = _probe(grid, xyz)[:, 0]
                    np.testing.assert_array_equal(np.unique(ranks), [0, 1, 2])
                    self.assertEqual(ranks[1], ranks[2])

    def test_empty_and_inactive(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=str(device), layout=layout):
                    empty = wp.empty(0, wp.vec3i, device=device)
                    zero = wp.empty(0, int, device=device)
                    for grid in (
                        build_blocks(empty, layout),
                        build_from_voxels(empty, layout),
                        build_grid(empty, zero, layout),
                    ):
                        self.assertEqual(grid.active_count, 0)
                        self.assertEqual(_probe(grid, [[0, 0, 0]])[0, 0], -1)
                    grid = build_grid(wp.zeros(1, wp.vec3i, device=device), wp.zeros(512, int, device=device), layout)
                    np.testing.assert_array_equal(_probe(grid, [[0, 0, 0]]), [[-1, 0, 1]])

    def test_strided_coordinates_and_signed_activity(self):
        for device in wp.get_devices():
            coordinates = wp.array([[-2, 0, 0], [9, 9, 9], [1, 0, 0], [9, 9, 9]], dtype=wp.vec3i, device=device)[::2]
            raw = np.zeros(2048, dtype=np.int32)
            raw[1::2] = 1  # Skipped elements deliberately disagree with the logical mask.
            raw[2 * np.array([31, 511, 512, 1023])] = [-2, 1, -3, 2147483647]
            flags = wp.array(raw, device=device)[::2]
            expected = [[-16, 3, 7], [-9, 7, 7], [8, 0, 0], [15, 7, 7]]
            voxels = wp.array(np.repeat(expected + expected[:1], 2, axis=0), dtype=wp.vec3i, device=device)[::2]
            for layout in ("tree", "hash"):
                with self.subTest(device=str(device), layout=layout):
                    grid = build_grid(coordinates, flags, layout)
                    self.assertEqual(grid.active_count, len(expected))
                    np.testing.assert_array_equal(_probe(grid, expected)[:, 0], np.arange(4))
                    sampled = build_from_voxels(voxels, layout)
                    self.assertEqual(sampled.active_count, len(expected))
                    np.testing.assert_array_equal(np.sort(_probe(sampled, expected)[:, 0]), np.arange(4))

    def test_negative_and_unrepresentable_input_strides(self):
        def reversed_view(storage):
            stride = storage.strides[0]
            return wp.array(
                ptr=storage.ptr + (len(storage) - 1) * stride,
                shape=storage.shape,
                strides=(-stride,),
                dtype=storage.dtype,
                device=storage.device,
            )

        for device in wp.get_devices():
            coord_storage = wp.array([[2, 0, 0], [-3, 0, 0]], wp.vec3i, device=device)
            coords = reversed_view(coord_storage)
            bits = np.zeros(1024, np.int32)
            bits[[1022, 14]] = [4, -1]
            flag_storage = wp.array(bits, device=device)
            flags = reversed_view(flag_storage)
            for layout in ("tree", "hash"):
                masked = build_grid(coords, flags, layout)
                np.testing.assert_array_equal(_probe(masked, [[-24, 0, 1], [23, 6, 1]])[:, 0], [0, 1])
                full = build_blocks(coords, layout)
                np.testing.assert_array_equal(_probe(full, [[-24, 0, 0], [23, 7, 7]])[:, 0], [0, 1023])
                listed = build_from_voxels(coords, layout)
                np.testing.assert_array_equal(np.sort(_probe(listed, [[2, 0, 0], [-3, 0, 0]])[:, 0]), [0, 1])
            with mock.patch.object(wp, "launch", side_effect=AssertionError("invalid view reached a kernel")):
                with mock.patch.object(coords, "strides", (2**31 + 12,)):
                    for build in (build_blocks, build_from_voxels):
                        with self.assertRaisesRegex(ValueError, "byte stride"):
                            build(coords)
                    with self.assertRaisesRegex(ValueError, "byte stride"):
                        build_grid(coords, flags)
                with mock.patch.object(flags, "strides", (-(2**31) - 4,)):
                    with self.assertRaisesRegex(ValueError, "byte stride"):
                        build_grid(coords, flags)

    def test_allocated_leaf_bounds(self):
        points = [[-(2**31), 11, 15], [2**31 - 1, -5, 8], [0, 9, 24]]
        leaf_keys = np.asarray(points, dtype=np.int32) >> 3
        for device in wp.get_devices():
            coords = wp.array(leaf_keys, wp.vec3i, device=device)
            voxels = wp.array(points, wp.vec3i, device=device)
            for layout in ("tree", "hash"):
                with self.subTest(layout=layout, device=device):
                    # An inactive allocated leaf still belongs in the broad-phase box.
                    for grid in (
                        build_blocks(coords, layout),
                        build_from_voxels(voxels, layout),
                        build_grid(coords, wp.zeros(512 * len(coords), int, device=device), layout),
                    ):
                        self.assertEqual(tuple(grid.directory.leaf_min), tuple(leaf_keys.min(axis=0)))
                        self.assertEqual(tuple(grid.directory.leaf_max), tuple(leaf_keys.max(axis=0)))
                    empty = build_blocks(wp.empty(0, wp.vec3i, device=device), layout)
                    self.assertEqual(tuple(empty.directory.leaf_min), (0, 0, 0))
                    self.assertEqual(tuple(empty.directory.leaf_max), (-1, -1, -1))

    def test_checked_address_and_rank(self):
        for device in wp.get_devices():
            coords = wp.zeros(1, dtype=wp.vec3i, device=device)
            offsets = wp.array([-2, -1, 0, 1, 511, 512, 2**31 - 1], dtype=int, device=device)
            result = wp.empty(len(offsets), wp.vec2i, device=device)
            full = build_blocks(coords, "hash")
            # Out-of-range seeds can arise in user-written gather/neighbor kernels.
            view = index_map(full, 777)
            wp.launch(_convert, len(offsets), [view, offsets], [result], device=device)
            np.testing.assert_array_equal(
                result.numpy(), [[-1, 777], [-1, 777], [0, 0], [1, 1], [511, 511], [-1, 777], [-1, 777]]
            )
            flags = np.zeros(512, np.int32)
            flags[511] = 1
            grid = build_grid(coords, wp.array(flags, device=device))
            view = index_map(grid, 777, wp.array([19], int, device=device))
            wp.launch(_convert, len(offsets), [view, offsets], [result], device=device)
            np.testing.assert_array_equal(
                result.numpy(), [[-1, 777], [-1, 777], [-1, 19], [-1, 777], [0, 777], [-1, 777], [-1, 777]]
            )

    def test_hash_collisions_preserve_coordinate_associations(self):
        # These keys have identical home buckets (low seven hash bits). The chain
        # wraps over the end of a 128-entry table. A miss must terminate there too.
        def bucket(x):
            h = (x * 73856093) & 0xFFFFFFFF
            h = ((h ^ (h >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
            return (h ^ (h >> 15)) & 127

        keys = [x for x in range(-8000, 8001) if bucket(x) == 126][:65]
        self.assertEqual(len(keys), 65)
        blocks = np.array([[key, 0, 0] for key in keys[:-1]], np.int32)
        flags = np.zeros((len(blocks), 512), np.int32)
        flags[:, [0, 31, 32, 510]] = 1
        slots = np.array([0, 31, 32, 510])
        local = np.stack([slots >> 6, (slots >> 3) & 7, slots & 7], axis=-1)
        voxels = (blocks[:, None, :] * 8 + local).reshape(-1, 3)
        stream = np.concatenate([voxels, voxels, voxels[::-1]])
        np.random.default_rng(384).shuffle(stream)
        probes = np.concatenate([voxels, [[keys[-1] * 8, 0, 0]], blocks * 8 + [7, 7, 7]])
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(layout=layout, device=str(device)):
                    leaves = wp.array(blocks, wp.vec3i, device=device)
                    grid = build_grid(leaves, wp.array(flags.ravel(), device=device), layout)
                    ranks = _probe(grid, probes)[:, 0]
                    np.testing.assert_array_equal(ranks[: len(voxels)], np.arange(len(voxels)))
                    self.assertTrue((ranks[len(voxels) :] == -1).all())
                    unordered = build_from_voxels(wp.array(stream, wp.vec3i, device=device), layout)
                    ranks = _probe(unordered, probes)[:, 0]
                    np.testing.assert_array_equal(np.sort(ranks[: len(voxels)]), np.arange(len(voxels)))
                    self.assertTrue((ranks[len(voxels) :] == -1).all())
                    with self.assertRaisesRegex(ValueError, "unique"):
                        build_blocks(wp.array(np.concatenate((blocks, blocks[:1])), wp.vec3i, device=device), layout)

    def test_invalid_input(self):
        for device in wp.get_devices():
            blocks = wp.zeros(2, dtype=wp.vec3i, device=device)
            for layout in ("tree", "hash"):
                with self.assertRaisesRegex(ValueError, "unique"):
                    build_blocks(blocks, layout)
                with self.assertRaisesRegex(ValueError, "signed 32"):
                    build_blocks(wp.array([[268435456, 0, 0]], dtype=wp.vec3i, device=device), layout)
            with self.assertRaises(ValueError):
                build_blocks(blocks, "other")
            with self.assertRaises(ValueError):
                build_grid(blocks, wp.zeros(511, int, device=device))
            with self.assertRaises(ValueError):
                build_grid(blocks, wp.zeros(1024, float, device=device))
