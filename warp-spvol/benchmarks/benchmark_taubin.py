# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time fixed-support smoothing and redistancing, including their neighbor maps."""

import warp as wp

import warp_spvol as sv


class VoxelTaubin:
    params = (["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ("layout", "device")

    def setup(self, layout, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        field = sv.level_set_torus(36, 8, half_width=4, layout=layout, device=device)
        view, rows = sv.value_to_index(field, value_range=(-4, 4), background=4)
        self.grid, self.values = view.grid, rows[: view.grid.active_count]
        sv.taubin_smooth(self.grid, self.values, 4, iterations=3)
        sv.redistance(self.grid, self.values, 4, iterations=12, smooth=3)
        sv.subcell_redistance(self.grid, self.values, band=4)
        wp.synchronize_device(device)

    def time_three_cycles(self, layout, device):
        sv.taubin_smooth(self.grid, self.values, 4, iterations=3)
        wp.synchronize_device(device)

    def time_complete_redistance(self, layout, device):
        sv.redistance(self.grid, self.values, 4, iterations=12, smooth=3)
        wp.synchronize_device(device)

    def time_subcell_redistance(self, layout, device):
        sv.subcell_redistance(self.grid, self.values, band=4)
        wp.synchronize_device(device)
