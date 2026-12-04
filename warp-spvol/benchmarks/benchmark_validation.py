# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time a full validation of a resident grid with irregular ownership and rank masks."""

import numpy as np
import warp as wp

import warp_spvol as sv


class ValidateGrid:
    params = (["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ["layout", "device"]

    def setup(self, layout, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        rng = np.random.default_rng(42)
        coords = rng.integers(-128, 128, (8192, 3), dtype=np.int32)
        self.grid = sv.build_from_voxels(wp.array(coords, wp.vec3i, device=device), layout)
        sv.validate_grid(self.grid)

    def time_validate(self, layout, device):
        sv.validate_grid(self.grid)
