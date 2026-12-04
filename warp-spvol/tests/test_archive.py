# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import io
import unittest

import numpy as np
import warp as wp

from warp_spvol._src.archive import load_archive, save_archive
from warp_spvol._src.field import index_map, value_field
from warp_spvol._src.grid import build_blocks, build_grid


def _roundtrip(source, *, device, layout=None, features=None):
    with io.BytesIO() as stream:
        save_archive(stream, source, features=features)
        stream.seek(0)
        return load_archive(stream, device=device, layout=layout, requires_grad=True)


class TestArchive(unittest.TestCase):
    def test_rebuild_with_different_layout(self):
        coords = wp.array([[-2, 0, 0], [0, 1, 2]], dtype=wp.vec3i, device="cpu")
        flags = np.zeros(1024, bool)
        flags[[31, 32, 61]] = True
        grid = build_grid(coords, wp.array(flags, device="cpu"))
        rows = wp.array([2, 3, 2], int, device="cpu")
        mapping = index_map(grid, 2, rows)
        original = np.arange(16, dtype=np.float32).reshape((4, 2, 2))
        for device in wp.get_devices():
            with self.subTest(device=str(device)):
                loaded, features = _roundtrip(
                    mapping, layout="hash", features=wp.array(original, device="cpu"), device=device
                )
                self.assertEqual(loaded.grid.directory.tree, 0)
                self.assertEqual(loaded.grid.active_count, 3)
                self.assertEqual(loaded.background_row, 2)
                self.assertEqual(loaded.feature_count, 4)
                self.assertTrue(features.requires_grad)
                self.assertEqual(features.device, device)
                np.testing.assert_array_equal(loaded.grid.masks.numpy(), grid.masks.numpy())
                np.testing.assert_array_equal(loaded.active_rows.numpy(), rows.numpy())
                np.testing.assert_array_equal(features.numpy(), original)

    def test_bfloat16_features_preserve_dtype_and_bits(self):
        grid = build_blocks(wp.empty(0, wp.vec3i, device="cpu"))
        mapping = index_map(grid, 0)
        bits = np.array([[0x3FC0, 0x8000, 0x7FC1]], dtype=np.uint16)
        source = wp.array(bits, dtype=wp.bfloat16, device="cpu")
        for device in wp.get_devices():
            _, features = _roundtrip(mapping, features=source, device=device)
            self.assertIs(features.dtype, wp.bfloat16)
            self.assertTrue(features.requires_grad)
            np.testing.assert_array_equal(features.view(wp.uint16).numpy(), bits)

    def test_value_empty_and_full(self):
        for n in (0, 1):
            leaves = wp.zeros(n, wp.vec3i, device="cpu")
            grid = build_blocks(leaves)
            values = wp.array(np.arange(n * 512, dtype=np.float32), device="cpu")
            field = value_field(grid, values, 3, tile_signs=wp.array([-1], wp.int8, device="cpu"), tile_shape=(1, 1, 1))
            result, features = _roundtrip(field, device="cpu")
            self.assertIsNone(features)
            self.assertTrue(result.values.requires_grad)
            np.testing.assert_array_equal(values.numpy(), result.values.numpy())
            self.assertEqual(result.background, 3)
            self.assertEqual(tuple(result.tile_shape), (1, 1, 1))
            np.testing.assert_array_equal(result.tile_signs.numpy(), [-1])
            self.assertEqual(_roundtrip(grid, device="cpu")[0].active_count, 512 * n)

    def test_corrupt_archives_and_feature_bounds(self):
        grid = build_blocks(wp.zeros(1, wp.vec3i, device="cpu"))
        mapping = index_map(grid, 544)
        stream = io.BytesIO()
        with self.assertRaises(ValueError):
            save_archive(stream, mapping, features=wp.empty(544, float, device="cpu"))
        save_archive(stream, mapping, compressed=False)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            arrays = dict(archive)
        for key, bad in (
            ("background_row", np.int32(-1)),
            ("format", np.array("unknown")),
            ("active_rows", np.zeros(4, np.int32)),
            ("activity", np.zeros((2, 64), np.uint8)),
            ("features", np.zeros((5, 2), np.float32)),
        ):
            with self.subTest(key=key):
                archive = io.BytesIO()
                np.savez(archive, **{**arrays, key: bad})
                archive.seek(0)
                with self.assertRaises(ValueError):
                    load_archive(archive, device="cpu")
