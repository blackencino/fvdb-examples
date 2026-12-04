# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


def _decode(code, curve):
    bits = f"{int(code):063b}"
    if curve == "morton":
        return [int(bits[j::3], 2) for j in (2, 1, 0)]
    # Independently invert the Hilbert key from its three transposed binary axes.
    point = [int(bits[j::3], 2) for j in range(3)]
    t = point[2] >> 1
    point[2] ^= point[1]
    point[1] ^= point[0]
    point[0] ^= t
    for bit in range(1, 21):
        high = 1 << bit
        for j in (2, 1, 0):
            if point[j] & high:
                point[0] ^= high - 1
            else:
                t = (point[0] ^ point[j]) & (high - 1)
                point[0] ^= t
                point[j] ^= t
    return point


class TestSpatialKeys(unittest.TestCase):
    def test_ranked_roundtrip_full_bit_width(self):
        rng = np.random.default_rng(913)
        # Share a few high-level tree nodes while exercising all 63 key bits.
        local = rng.integers(0, 32, size=(256, 3))
        local += (2**21 - 32) * rng.integers(0, 2, (256, 3))
        local = np.vstack((np.zeros(3, int), np.full(3, 2**21 - 1), local))
        start = np.array([-(2**31), 2**31 - 2**21, -172352])
        coords = (local + start).astype(np.int32)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_from_voxels(wp.array(coords, wp.vec3i, device=device), layout)
                p = sv.active_voxels(grid).numpy().astype(np.int64) - start
                for curve in ("morton", "hilbert"):
                    for order in ("xyz", "zyx"):
                        with self.subTest(device=str(device), layout=layout, curve=curve, order=order):
                            keys = sv.spatial_keys(grid, curve, axis_order=order)
                            self.assertEqual(keys.dtype, wp.int64)
                            self.assertEqual(keys.device, grid.leaf_coords.device)
                            encoded = keys.numpy()
                            self.assertTrue(np.all(encoded >= 0))
                            self.assertEqual(len(np.unique(encoded)), len(p))
                            actual = np.array([_decode(k, curve) for k in encoded])
                            np.testing.assert_array_equal(actual, p if order == "xyz" else p[:, ::-1])
                            np.testing.assert_array_equal(
                                encoded, sv.spatial_keys(grid, curve, axis_order=order, origin=start).numpy()
                            )
                            if curve == "morton":
                                self.assertEqual(encoded.max(), 2**63 - 1)

    def test_curve_order_in_a_complete_leaf(self):
        for device in wp.get_devices():
            grid = sv.build_blocks(wp.array([[-4, 2, 7]], wp.vec3i, device=device))
            coords = sv.active_voxels(grid).numpy()
            origin = coords.min(0)
            for order in ("xyz", "zyx"):
                hilbert = sv.spatial_keys(grid, "hilbert", axis_order=order).numpy()
                np.testing.assert_array_equal(np.sort(hilbert), np.arange(512))
                self.assertTrue(np.all(np.abs(np.diff(coords[np.argsort(hilbert)], axis=0)).sum(1) == 1))
                morton = sv.spatial_keys(grid, axis_order=order).numpy()
                basis = {tuple(p - origin): k for p, k in zip(coords, morton, strict=True)}
                self.assertEqual(
                    [basis[tuple(p)] for p in np.eye(3, dtype=int)], [1, 2, 4] if order == "xyz" else [4, 2, 1]
                )

    def test_checked_domain_and_inactive_leaves(self):
        leaves = np.array([[-11, -3, 2], [2**25, 0, 0]], np.int32)
        mask = np.zeros(1024, bool)
        mask[83] = True
        for device in wp.get_devices():
            g = sv.build_grid(wp.array(leaves, wp.vec3i, device=device), wp.array(mask, device=device), "hash")
            xyz = sv.active_voxels(g).numpy()[0].astype(np.int64)
            for curve in ("morton", "hilbert"):
                np.testing.assert_array_equal(sv.spatial_keys(g, curve).numpy(), [0])
                shifted = sv.spatial_keys(g, curve, origin=xyz - 1).numpy()
                self.assertEqual(_decode(shifted[0], curve), [1, 1, 1])
                for bad in (xyz + np.array([0, 1, 0]), xyz - np.array([0, 0, 2**21])):
                    with self.assertRaisesRegex(ValueError, "21-bit"):
                        sv.spatial_keys(g, curve, origin=bad)
                wide = sv.build_from_voxels(wp.array([[0, 0, 0], [2**21, 0, 0]], wp.vec3i, device=device), "hash")
                with self.assertRaisesRegex(ValueError, "21-bit"):
                    sv.spatial_keys(wide, curve)
            empty = sv.build_blocks(wp.empty(0, wp.vec3i, device=device))
            self.assertEqual(len(sv.spatial_keys(empty, "hilbert")), 0)
            for kwargs in (
                {"axis_order": "yzx"},
                {"curve": "none"},
                {"origin": (0, 0.5, 0)},
                {"origin": (2**31, 0, 0)},
            ):
                with self.assertRaises(ValueError):
                    sv.spatial_keys(empty, **kwargs)
