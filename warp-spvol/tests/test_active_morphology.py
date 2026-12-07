# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import itertools
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol._src import active_morphology


def _stencil(neighbors):
    order = {6: 1, 18: 2, 26: 3}[neighbors]
    return [d for d in itertools.product(range(-1, 2), repeat=3) if sum(map(abs, d)) <= order]


def _step(s, stencil, dilate):
    if dilate:
        grown = {(x + i, y + j, z + k) for x, y, z in s for i, j, k in stencil}
        return {p for p in grown if min(p) >= -(2**31) and max(p) < 2**31}
    return {(x, y, z) for x, y, z in s if all((x + i, y + j, z + k) in s for i, j, k in stencil)}


def _set(grid):
    return set(map(tuple, sv.active_voxels(grid).numpy().tolist()))


class TestActiveMorphology(unittest.TestCase):
    def test_random_signed_and_hierarchy_crossings(self):
        rng = np.random.default_rng(73304)
        local = np.indices((9, 9, 9)).reshape(3, -1).T
        block = local - 5
        boundary = local[rng.random(len(local)) < 0.31] + [4092, -131, -3]
        pts = np.concatenate([block, boundary, [[7, 7, 7], [-10, -9, -8]]]).astype(np.int32)
        active = set(map(tuple, pts.tolist()))
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                g = sv.build_from_voxels(wp.array(pts, wp.vec3i, device=device), layout)
                for n in (6, 18, 26):
                    stencil = _stencil(n)
                    for expand, func in ((True, sv.dilate_topology), (False, sv.erode_topology)):
                        with self.subTest(device=str(device), layout=layout, neighbors=n, dilate=expand):
                            expected = active
                            for radius in (1, 2):
                                expected = _step(expected, stencil, expand)
                                new = func(g, radius, n)
                                self.assertEqual(_set(new), expected)
                                self.assertEqual(
                                    len(new.leaf_coords), len({tuple(v // 8 for v in p) for p in expected})
                                )
                                self.assertEqual(new.directory.tree, g.directory.tree)
                                self.assertEqual(new.active_count, len(expected))
                self.assertEqual(_set(g), active)

    def test_full_allocated_and_lattice_limits(self):
        lo, hi = -(2**31), 2**31 - 1
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                leaves = wp.array([[lo // 8, 0, 0], [hi // 8, 0, 0]], wp.vec3i, device=device)
                full = sv.build_blocks(leaves, layout)
                active = _set(full)
                for func, dilate in ((sv.dilate_topology, True), (sv.erode_topology, False)):
                    self.assertIs(func(full, 0), full)
                    result = func(full, 1, 26)
                    self.assertEqual(_set(result), _step(active, _stencil(26), dilate))
                    self.assertFalse(any(lo + 10 < p[0] < hi - 10 for p in _set(result)))
                inactive = sv.build_grid(leaves, wp.zeros(1024, dtype=bool, device=device), layout)
                for func in (sv.dilate_topology, sv.erode_topology):
                    self.assertEqual(len(func(inactive).leaf_coords), 0)
                    empty = sv.build_blocks(wp.empty(0, wp.vec3i, device=device), layout)
                    self.assertEqual(func(empty, 3).active_count, 0)

    def test_reject_impossible_single_seed_before_expansion(self):
        # Stop valid requests at the first growth iteration. No large array is allocated.
        limits = [-(2**31)] * 3
        for device in wp.get_devices():
            center = sv.build_from_voxels(wp.array([[0, 0, 0]], wp.vec3i, device=device), "hash")
            corner = sv.build_from_voxels(wp.array([limits], wp.vec3i, device=device), "hash")
            mixed = sv.build_from_voxels(wp.array([limits, [0, 0, 0]], wp.vec3i, device=device), "hash")
            with patch("warp_spvol._src.active_morphology._dilated_leaves", side_effect=AssertionError("expand")):
                for radius, neighbors in ((1250, 6), (700, 18), (700, 26), (644, 26)):
                    for grid in (center, mixed):
                        with self.assertRaisesRegex(ValueError, "footprint exceeds"):
                            sv.dilate_topology(grid, radius, neighbors)
                    with self.assertRaisesRegex(AssertionError, "expand"):
                        sv.dilate_topology(corner, radius, neighbors)
                with self.assertRaisesRegex(ValueError, "footprint exceeds"):
                    sv.dilate_topology(corner, 2**40, 6)

    def test_frontier_keys_scale_with_touched_leaves(self):
        # Two disjoint full blocks have 1,024 active voxels but emit one key per
        # touched leaf. An interior seed needs no candidate allocation at all.
        for device in wp.get_devices():
            coords = wp.array([[-20, 0, 0], [20, 0, 0]], wp.vec3i, device=device)
            grid = sv.build_blocks(coords, "hash")
            interior = sv.build_from_voxels(wp.array([[3, 3, 3]], wp.vec3i, device=device), "hash")
            for neighbors, count in ((6, 896), (18, 992), (26, 1000)):
                with patch.object(active_morphology, "_unique_keys", wraps=active_morphology._unique_keys) as collect:
                    dilated = sv.dilate_topology(grid, neighbors=neighbors)
                    collect.assert_called_once()
                    self.assertEqual(len(collect.call_args.args[0]), 2 * (neighbors + 1))
                    self.assertEqual(dilated.active_count, 2 * count)
                    collect.reset_mock()
                    self.assertEqual(sv.dilate_topology(interior, neighbors=neighbors).active_count, neighbors + 1)
                    collect.assert_not_called()

    def test_single_and_disconnected_allocated_leaves(self):
        for device in wp.get_devices():
            coords = wp.array([[0, 0, 0], [10, 3, -2]], wp.vec3i, device=device)
            bits = np.zeros(1024, dtype=bool)
            bits[0] = True
            g = sv.build_grid(coords, wp.array(bits, device=device), "hash")
            for n in (6, 18, 26):
                d = sv.dilate_topology(g, 1, n)
                self.assertEqual(_set(d), set(_stencil(n)))
                self.assertEqual(sv.erode_topology(g, 1, n).active_count, 0)
            with self.assertRaisesRegex(ValueError, "radius"):
                sv.dilate_topology(g, -1)
            with self.assertRaisesRegex(ValueError, "neighbors"):
                sv.erode_topology(g, neighbors=8)
