# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


def _clone(grid):
    result = sv.Grid()
    result.assign(grid)
    return result


def _change(array, index, value):
    data = array.numpy().copy()
    data[index] = value
    return wp.array(data, dtype=array.dtype, device=array.device)


class TestValidation(unittest.TestCase):
    def test_empty_dense_masked_and_reconstructed(self):
        points = np.array([[-(2**31), 4, 8], [2**31 - 1, -9, 0], [7, 0, 7], [256, -8, 3], [7, 0, 7]], np.int32)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                empty = sv.build_blocks(wp.empty(0, wp.vec3i, device=device), layout)
                dense = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device), layout)
                masked = sv.build_from_voxels(wp.array(points, wp.vec3i, device=device), layout)
                # Both active and wholly inactive allocated leaves are valid.
                inactive = sv.build_grid(
                    wp.zeros(1, wp.vec3i, device=device), wp.zeros(512, int, device=device), layout
                )
                for grid in (empty, dense, masked, inactive):
                    with self.subTest(device=str(device), layout=layout, count=grid.active_count):
                        self.assertIsNone(sv.validate_grid(grid))
                dense.active_count = 0
                with self.assertRaisesRegex(ValueError, "dense ranks"):
                    sv.validate_grid(dense)

    def test_corrupt_bucket_ids_and_probe_chain(self):
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.array([[3, 2, 1], [-4, 0, 0]], wp.vec3i, device=device), "hash")
            buckets = grid.directory.buckets
            live = np.flatnonzero(buckets.numpy())
            vacant = np.flatnonzero(buckets.numpy() == 0)
            for index, value in ((live[0], -1), (live[0], 3), (live[0], 0), (vacant[0], 1)):
                bad = _clone(grid)
                bad.directory.buckets = _change(buckets, index, value)
                with self.assertRaisesRegex(ValueError, "bucket"):
                    sv.validate_grid(bad)
            bad = _clone(grid)
            bad.directory.buckets = wp.full(len(buckets), 1, int, device=device)
            with self.assertRaisesRegex(ValueError, "bucket"):
                sv.validate_grid(bad)
            bad = _clone(grid)
            bad.directory.buckets = wp.zeros(3, int, device=device)
            with self.assertRaisesRegex(ValueError, "power-of-two"):
                sv.validate_grid(bad)
            single = sv.build_blocks(wp.array([[1, 0, 0]], wp.vec3i, device=device), "tree")
            single.directory.buckets = wp.array(np.roll(single.directory.buckets.numpy(), 1), dtype=int, device=device)
            with self.assertRaisesRegex(ValueError, "unreachable"):
                sv.validate_grid(single)  # Single-root fast lookup otherwise bypasses these buckets.
            self.assertIsNone(sv.validate_grid(grid))

    def test_aliases_missing_pages_and_extents(self):
        leaves = np.array([[0, 0, 0], [0, 0, 1], [-1, 0, 0], [32, 0, 0]], np.int32)
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.array(leaves, wp.vec3i, device=device))
            for name in ("lower_children", "upper_children"):
                src = getattr(grid.directory, name)
                entries = src.numpy()
                live = np.flatnonzero(entries)
                empty = np.flatnonzero(entries == 0)
                for index, value in (
                    (live[0], -(2**31)),
                    (live[0], 2**31 - 1),
                    (live[0], 0),
                    (empty[0], int(entries[live[0]])),
                ):
                    bad = _clone(grid)
                    setattr(bad.directory, name, _change(src, index, value))
                    with self.assertRaisesRegex(ValueError, name[:5]):
                        sv.validate_grid(bad)
                bad = _clone(grid)
                setattr(bad.directory, name, src[:-1])
                with self.assertRaisesRegex(ValueError, "table shape"):
                    sv.validate_grid(bad)
            bad = _clone(grid)
            entries = grid.directory.lower_children.numpy().copy()
            live = np.flatnonzero(entries)
            entries[live[:2]] = entries[live[:2][::-1]]
            bad.directory.lower_children = wp.array(entries, device=device)
            with self.assertRaisesRegex(ValueError, "own row"):
                sv.validate_grid(bad)
            bad = _clone(grid)
            bad.leaf_coords = _change(grid.leaf_coords, 1, leaves[0])
            with self.assertRaisesRegex(ValueError, "own row"):
                sv.validate_grid(bad)
            bad = _clone(grid)
            bad.leaf_coords = _change(grid.leaf_coords, 1, [268435456, 0, 0])
            with self.assertRaisesRegex(ValueError, "signed voxel lattice"):
                sv.validate_grid(bad)
            bad = _clone(grid)
            bad.directory.leaf_max = wp.vec3i(0)
            with self.assertRaisesRegex(ValueError, "cached leaf bounds"):
                sv.validate_grid(bad)

    def test_mask_prefix_overflow_and_sentinel(self):
        for device in wp.get_devices():
            points = wp.array([[0, 0, 0], [0, 7, 7], [7, 7, 7]], wp.vec3i, device=device)
            grid = sv.build_from_voxels(points)
            for index, value in ((0, 1), (1, 2**31 - 1), (2, -(2**31)), (-1, 4)):
                bad = _clone(grid)
                bad.bases = _change(grid.bases, index, value)
                with self.assertRaisesRegex(ValueError, "rank prefix"):
                    sv.validate_grid(bad)
            bad = _clone(grid)
            bad.masks = _change(grid.masks, 0, np.uint32(0))
            with self.assertRaisesRegex(ValueError, "rank prefix"):
                sv.validate_grid(bad)
            bad = _clone(grid)
            # Inverse rank lookup needs the terminal count for ranks in the final word.
            self.assertNotEqual(grid.masks.numpy()[-1], 0)
            bad.bases = grid.bases[:-1]
            with self.assertRaisesRegex(ValueError, "rank base"):
                sv.validate_grid(bad)
            # Changing a mask while preserving its per-word population defines another valid topology.
            bad = _clone(grid)
            bad.masks = _change(grid.masks, 0, np.uint32(1 << 4))
            self.assertIsNone(sv.validate_grid(bad))
            bad = _clone(grid)
            bad.active_count += 1
            with self.assertRaisesRegex(ValueError, "rank prefix"):
                sv.validate_grid(bad)

    def test_invalid_descriptors_before_launch(self):
        with self.assertRaises(TypeError):
            sv.validate_grid(None)
        with self.assertRaisesRegex(ValueError, "leaf coordinates"):
            sv.validate_grid(sv.Grid())
        for device in wp.get_devices():
            g = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device), "hash")
            bad = _clone(g)
            bad.directory.tree = -1
            with self.assertRaisesRegex(ValueError, "directory layout"):
                sv.validate_grid(bad)
            if device.is_cuda:
                bad = _clone(g)
                bad.directory.keys = g.directory.keys.to("cpu")
                with self.assertRaisesRegex(ValueError, "device"):
                    sv.validate_grid(bad)
