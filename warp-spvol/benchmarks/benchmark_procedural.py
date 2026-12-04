# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Bounded scalar sampling with a mixture of active constant and varying blocks."""

import warp as wp

import warp_spvol as sv


@wp.func
def _material(p: wp.vec3i):
    i = p[0] & 31
    if i < 8:
        return 2.0
    if i >= 16 and (p[1] & 3) == 0:
        return 1.0 + 0.25 * float(p[2] & 7)
    return 0.0


class ProceduralField:
    params = ([32, 96], ["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ("size", "layout", "device")

    def setup(self, size, layout, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        self.lower = (-size // 2,) * 3
        self.upper = (size // 2 - 1,) * 3
        f = sv.field_from_function(_material, self.lower, self.upper, layout=layout, device=device)
        if f.grid.active_count != 3 * size**3 // 8:
            raise ValueError("unexpected procedural active mask")
        wp.synchronize_device(device)

    def time_sample(self, size, layout, device):
        sv.field_from_function(_material, self.lower, self.upper, layout=layout, device=device)
        wp.synchronize_device(device)
