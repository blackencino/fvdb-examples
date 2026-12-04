# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time analytic narrow-band level set construction from scalar parameters."""

import warp as wp

import warp_spvol as sv


class AnalyticLevelSet:
    params = (["sphere", "torus"], ["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ("primitive", "layout", "device")

    def setup(self, primitive, layout, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        self.build, self.radii = (
            (sv.level_set_sphere, (40.0,)) if primitive == "sphere" else (sv.level_set_torus, (36.0, 12.0))
        )
        self.kwargs = {"center": (0.125, -2.25, 0.375), "layout": layout, "device": device}
        field = self.build(*self.radii, **self.kwargs)
        if field.grid.active_count == 0 or field.background != 3.0:
            raise ValueError("expected a nonempty signed level set")
        wp.synchronize_device(device)

    def time_build(self, primitive, layout, device):
        self.build(*self.radii, **self.kwargs)
        wp.synchronize_device(device)
