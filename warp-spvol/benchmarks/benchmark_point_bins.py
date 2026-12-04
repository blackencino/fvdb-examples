# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time grouping and scattering on a resident clustered point cloud."""

import numpy as np
import warp as wp

import warp_spvol as sv


class PointBins:
    params = (["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ("layout", "device")

    def setup(self, layout, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        rng = np.random.default_rng(811)
        xyz = rng.normal(scale=(8, 2, 8), size=(20000, 3)).astype(np.float64)
        self.xyz = wp.array(xyz, wp.vec3d, device=device)
        self.grid, offsets, ids = sv.bin_points(self.xyz, layout=layout)
        floor = np.floor(xyz)
        expected = len(np.unique(floor + (xyz - floor >= 0.5), axis=0))
        if self.grid.active_count != expected or len(ids) != len(xyz) or int(offsets[-1:].numpy()[0]) != len(xyz):
            raise ValueError("incorrect point bin counts")
        sv.scatter_points(self.grid, 4)
        wp.synchronize_device(device)

    def time_group(self, layout, device):
        sv.bin_points(self.xyz, layout=layout)
        wp.synchronize_device(device)

    def time_scatter(self, layout, device):
        sv.scatter_points(self.grid, 4)
        wp.synchronize_device(device)

    def time_linear_support(self, layout, device):
        sv.build_from_points(self.xyz, support="linear", layout=layout)
        wp.synchronize_device(device)


class PointOffsets:
    params = ([8, 16], ["cpu", "cuda:0"])
    param_names = ("bits", "device")

    def setup(self, bits, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        xyz = np.random.default_rng(91).normal(size=(100_000, 3))
        self.points = wp.array(xyz, wp.vec3d, device=device)
        centers = np.floor(xyz + 0.5)
        codes = sv.quantize_point_offsets(self.points, bits=bits).numpy()
        reconstructed = centers + ((codes.astype(np.float64) + 0.5) / (1 << bits) - 0.5)
        if np.abs(reconstructed - xyz).max() > 2.0 ** (-bits - 1):
            raise ValueError("subvoxel encoding exceeds its error bound")

    def time_pack(self, bits, device):
        sv.quantize_point_offsets(self.points, bits=bits)
        wp.synchronize_device(device)
