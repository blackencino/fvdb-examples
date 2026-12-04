# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Compare on-demand and precomputed inverse addressing for scattered active ranks."""

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel(enable_backward=False)
def _lookup(grid: sv.Grid, ranks: wp.array[int], table: wp.array[int], out: wp.array[int]):
    i = wp.tid()
    rank = ranks[i]
    if table.shape[0]:
        out[i] = table[rank]
    else:
        out[i] = sv.address_from_rank(grid, rank)


class ActiveRankLookup:
    params = (["on_demand", "precomputed"], ["cpu", "cuda:0"])
    param_names = ("method", "device")

    def setup(self, method, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        rng = np.random.default_rng(1939)
        leaves = np.indices((16, 16, 16), dtype=np.int32).reshape(3, -1).T - 8
        mask = rng.random(len(leaves) * 512) < 0.125
        self.grid = sv.build_grid(wp.array(leaves, wp.vec3i, device=device), wp.array(mask, device=device))
        order = rng.permutation(self.grid.active_count).astype(np.int32)
        self.ranks = wp.array(order, device=device)
        self.out = wp.empty_like(self.ranks)
        self.table = sv.active_addresses(self.grid) if method == "precomputed" else wp.empty(0, int, device=device)
        self.time_lookup(method, device)
        np.testing.assert_array_equal(self.out.numpy(), np.flatnonzero(mask)[order])

    def time_lookup(self, method, device):
        wp.launch(_lookup, len(self.out), [self.grid, self.ranks, self.table, self.out], device=device)
        wp.synchronize_device(device)
