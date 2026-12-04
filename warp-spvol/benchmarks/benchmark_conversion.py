# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time conversion of resident, masked scalar fields with an ordinary indexed background."""

import numpy as np
import warp as wp

import warp_spvol as sv


class ScalarConversion:
    params = (["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ("layout", "device")

    def setup(self, layout, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        leaves = np.indices((8, 8, 8), dtype=np.int32).reshape(3, -1).T - 4
        flags = np.arange(len(leaves) * 512) % 5 < 2
        grid = sv.build_grid(wp.array(leaves, wp.vec3i, device=device), wp.array(flags, device=device), layout)
        self.view = sv.index_map(grid, 1, wp.array(np.arange(grid.active_count) % 31, int, device=device))
        self.rows = wp.array(np.arange(31, dtype=np.float32) - 15, device=device)
        self.field = sv.index_to_value(self.view, self.rows)
        packed, rows = sv.value_to_index(self.field, value_range=(-3, 3))
        values = (np.arange(grid.active_count) % 31) - 15
        np.testing.assert_array_equal(rows.numpy()[:-1], values[np.abs(values) < 3])
        if packed.background_row != len(rows) - 1 or rows.numpy()[-1] != -14:
            raise ValueError("incorrect compact feature count or indexed background")

    def time_index_to_value(self, layout, device):
        sv.index_to_value(self.view, self.rows)
        wp.synchronize_device(device)

    def time_value_to_band_index(self, layout, device):
        sv.value_to_index(self.field, value_range=(-3, 3))
        wp.synchronize_device(device)

    def time_materialize_blocks(self, layout, device):
        sv.materialize_blocks(self.field)
        wp.synchronize_device(device)
