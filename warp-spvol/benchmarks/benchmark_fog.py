# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Convert a resident sphere to a filled density volume."""

import warp as wp

import warp_spvol as sv


class LevelSetFog:
    params = ([16, 48], ["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ("radius", "layout", "device")

    def setup(self, radius, layout, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        self.field = sv.level_set_sphere(radius, device=device, layout=layout)
        self.fog = sv.level_set_to_fog(self.field)
        # Count every integer lattice point in the closed ball.
        expected = sum(
            2 * int((radius**2 - x**2 - y**2) ** 0.5) + 1
            for x in range(-radius, radius + 1)
            for y in range(-radius, radius + 1)
            if x**2 + y**2 <= radius**2
        )
        if self.fog.grid.active_count != expected:
            raise ValueError("fog topology differs from the closed ball")
        wp.synchronize_device(device)

    def time_convert(self, radius, layout, device):
        sv.level_set_to_fog(self.field)
        wp.synchronize_device(device)

    def time_integral(self, radius, layout, device):
        sv.measure_fog(self.field)
        wp.synchronize_device(device)

    def track_value_bytes(self, radius, layout, device):
        return self.fog.values.size * 4

    track_value_bytes.unit = "bytes"
