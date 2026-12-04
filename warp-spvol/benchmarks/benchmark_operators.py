# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""End-to-end resident geometry benchmarks. Inputs are prebuilt and all outputs synchronized."""

import itertools

import numpy as np
import warp as wp

import warp_spvol as sp


def _fixture():
    # Both surfaces approach a leaf seam and fit within the interpolation band.
    n = 4
    coords = np.array(list(itertools.product(range(n), repeat=3)), dtype=np.int32)
    local = np.stack(np.indices((8,) * 3), axis=-1).reshape(-1, 3)
    p = (8 * coords[:, None, :] + local).reshape(-1, 3)
    a = np.linalg.norm((p - [17.0, 14.3, 15.4]) / [1.0, 1.25, 0.82], axis=-1) - 10
    b = np.linalg.norm(p - [13.0, 16.0, 15.0], axis=-1) - 8.5
    return coords, np.clip(a, -4, 4).astype(np.float32), np.clip(b, -4, 4).astype(np.float32)


class OperatorSuite:
    """Fixed-grid CSG, morphology, advection, constrained curvature, and distance-band reconstruction."""

    params = (
        ["tree", "hash"],
        [
            "csg",
            "csg_field",
            "ball_dilate",
            "box_open",
            "constrained_mcf",
            "linear_advection",
            "cubic_advection",
            "reinitialize",
            "rebuild",
        ],
        ["cpu", "cuda:0"],
    )
    param_names = ("layout", "algorithm", "device")

    def setup(self, layout, algorithm, device):
        if device == "cuda:0" and not wp.is_cuda_available():
            raise NotImplementedError
        self.device = device
        coords, a, b = _fixture()
        grid = sp.build_blocks(wp.array(coords, dtype=wp.vec3i, device=device), layout=layout)
        self.a = sp.value_field(grid, wp.array(a, device=device), 4)
        self.b = sp.value_field(grid, wp.array(b, device=device), 4)
        self.velocity = wp.array([[0.3, -0.52, 0.19]], dtype=wp.vec3, device=self.device)
        self.time_end_to_end(layout, algorithm, device)

    def time_end_to_end(self, layout, algorithm, device):
        if algorithm == "csg":
            sp.csg(self.a, self.b, self.a.grid, "difference")
        elif algorithm == "csg_field":
            sp.csg_field(self.a, self.b, "difference")
        elif algorithm == "ball_dilate":
            sp.morphology(self.a, "dilate", radius=2, shape="ball")
        elif algorithm == "box_open":
            sp.morphology(self.a, "open", radius=2)
        elif algorithm == "constrained_mcf":
            sp.mean_curvature_flow(self.a, 0.1, steps=3, half_width=4)
        elif algorithm in ("linear_advection", "cubic_advection"):
            method = "linear" if algorithm == "linear_advection" else "monotone_cubic"
            sp.advect(self.a, self.velocity, 1, interpolation=method)
        elif algorithm == "reinitialize":
            sp.reinitialize_sdf(self.a, 4)
        else:
            sp.rebuild_band(self.a, 4)
        wp.synchronize_device(self.device)


@wp.kernel
def _fill_native(volume: wp.uint64, coords: wp.array[wp.vec3i], data: wp.array[float]):
    i = wp.tid()
    p = sp.slot_coord(coords[i >> 9], i)
    wp.volume_store_f(volume, p[0], p[1], p[2], data[i])


@wp.kernel
def _native_difference(
    a: wp.uint64, b: wp.uint64, coords: wp.array[wp.vec3i], shift: wp.transform, out: wp.array[float]
):
    i = wp.tid()
    p = sp.slot_coord(coords[i >> 9], i)
    first = wp.volume_lookup_f(a, p[0], p[1], p[2])
    second = wp.volume_sample_f(b, wp.transform_point(shift, wp.vec3(p)), wp.Volume.LINEAR)
    out[i] = wp.max(first, -second)


class TransformedDifference:
    """The same rigidly translated cutter sampled from two resident value grids."""

    params = ["tree", "hash", "nanovdb-value"]
    param_names = ["layout"]

    def setup(self, layout):
        if not wp.is_cuda_available() or (layout == "nanovdb-value" and not hasattr(wp, "Volume")):
            raise NotImplementedError
        self.device = "cuda:0"
        coords, a, b = _fixture()
        self.coords = wp.array(coords, dtype=wp.vec3i, device=self.device)
        self.n = len(a)
        first, second = (wp.array(v, device=self.device) for v in (a, b))
        self.shift = wp.transform(wp.vec3(-0.5, 0, 0), wp.quat(0, 0, 0, 1))
        if layout == "nanovdb-value":
            origins = wp.array(coords * 8, wp.vec3i, device=self.device)
            self.a = wp.Volume.allocate_by_tiles(origins, 1.0, bg_value=4.0, device=self.device)
            self.b = wp.Volume.allocate_by_tiles(origins, 1.0, bg_value=4.0, device=self.device)
            for volume, values in ((self.a, first), (self.b, second)):
                wp.launch(_fill_native, self.n, [volume.id, self.coords, values], device=self.device)
        else:
            self.grid = sp.build_blocks(self.coords, layout=layout)
            self.a = sp.value_field(self.grid, first, 4)
            self.b = sp.value_field(self.grid, second, 4)
        # Undo leaf packing to shift the half-voxel stencil in Cartesian coordinates.
        dense = b.reshape(4, 4, 4, 8, 8, 8).transpose(0, 3, 1, 4, 2, 5).reshape(32, 32, 32)
        prev = np.pad(dense[:-1], ((1, 0), (0, 0), (0, 0)), constant_values=4)
        sampled = (0.5 * (dense + prev)).reshape(4, 8, 4, 8, 4, 8).transpose(0, 2, 4, 1, 3, 5).flatten()
        np.testing.assert_allclose(self._evaluate(layout).numpy(), np.maximum(a, -sampled), atol=2e-6)

    def _evaluate(self, layout):
        if layout == "nanovdb-value":
            out = wp.empty(self.n, float, device=self.device)
            wp.launch(
                _native_difference, self.n, [self.a.id, self.b.id, self.coords, self.shift], [out], device=self.device
            )
            return out
        return sp.csg(self.a, self.b, self.grid, "difference", target_to_b=self.shift)

    def time_difference(self, layout):
        self._evaluate(layout)
        wp.synchronize_device(self.device)
