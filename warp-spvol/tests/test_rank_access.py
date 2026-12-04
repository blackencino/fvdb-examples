# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _decode(grid: sv.Grid, ranks: wp.array[int], slots: wp.array[int], roundtrip: wp.array[int]):
    i = wp.tid()
    slot = sv.address_from_rank(grid, ranks[i])
    slots[i] = slot
    roundtrip[i] = sv.rank_from_address(grid, slot)


class TestRankAccess(unittest.TestCase):
    def test_random_masks_empty_words_and_partial_words(self):
        rng = np.random.default_rng(741)
        n = 57
        local_xyz = np.indices((8, 8, 8), dtype=np.int32).reshape(3, -1).T
        leaves = np.column_stack((rng.permutation(n) - 25, 2 - np.arange(n), np.arange(n) % 5)).astype(np.int32)
        indices = (leaves[:, None] * 8 + local_xyz).reshape(-1, 3)
        occupancy = rng.uniform(size=(n, 16, 1))
        occupancy[::3] = 0
        occupancy[1::5] = 1
        masked = (rng.random((n, 16, 32)) < occupancy).reshape(-1)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                for flags in (np.zeros_like(masked), np.ones_like(masked), masked):
                    with self.subTest(device=device, layout=layout, active=flags.sum()):
                        grid = sv.build_grid(
                            wp.array(leaves, wp.vec3i, device=device), wp.array(flags, device=device), layout
                        )
                        active = np.flatnonzero(flags)
                        expected = rng.permutation(len(active)).astype(np.int32)
                        queries = np.r_[[2**31 - 1, -1], expected, len(active)].astype(np.int32)
                        ranks = wp.array(queries, device=device)
                        slots = wp.empty_like(ranks)
                        back = wp.empty_like(ranks)
                        wp.launch(_decode, len(queries), [grid, ranks, slots, back], device=device)
                        np.testing.assert_array_equal(slots.numpy(), np.r_[-1, -1, active[expected], -1])
                        np.testing.assert_array_equal(back.numpy(), np.r_[-1, -1, expected, -1])
                        np.testing.assert_array_equal(sv.active_addresses(grid).numpy(), active)
                        np.testing.assert_array_equal(sv.active_voxels(grid).numpy(), indices[active])
