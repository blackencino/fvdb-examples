# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Size and encoding time of a resident narrow-band scalar field."""

import warp as wp

import warp_spvol as sv

from .benchmark_operators import _fixture


class LeafQuantization:
    params = ([1.0, 0.01, 0.0], [False, True], ["cpu", "cuda:0"])
    param_names = ["tolerance", "dither", "device"]

    def setup(self, tolerance, dither, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        coords, values, _ = _fixture()
        grid = sv.build_blocks(wp.array(coords, wp.vec3i, device=device))
        self.field = sv.value_field(grid, wp.array(values, device=device))
        self.encoded = sv.quantize_field(self.field, tolerance=tolerance, dither=dither)
        wp.synchronize_device(device)

    def time_encode(self, tolerance, dither, device):
        sv.quantize_field(self.field, tolerance=tolerance, dither=dither)
        wp.synchronize_device(device)

    def track_payload_bits_per_voxel(self, tolerance, dither, device):
        return 32 * self.encoded.words.size / self.field.values.size
