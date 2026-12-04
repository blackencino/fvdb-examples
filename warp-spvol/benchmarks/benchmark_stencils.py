# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Query surface normals and curvatures across a scalar level set."""

import numpy as np
import warp as wp

import warp_spvol as sv

from . import benchmark_operators

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _normals(field: sv.ValueField, points: wp.array[wp.vec3i], normals: wp.array[wp.vec3]):
    i = wp.tid()
    s = sv.face_stencil(field, points[i])
    normal = wp.vec3(0.0)
    if sv.stencil_intersects(s):
        normal = wp.normalize(sv.stencil_gradient(s))
    normals[i] = normal


@wp.kernel
def _curvature(field: sv.ValueField, points: wp.array[wp.vec3i], threshold: wp.float64, out: wp.array[wp.vec4]):
    i = wp.tid()
    g, h = sv.field_derivatives(field, points[i])
    k = sv.surface_curvatures(g, h, threshold)
    out[i] = wp.vec4(float(k.mean), float(k.gaussian), float(k.minimum), float(k.maximum))


def _inputs(layout, device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        raise NotImplementedError
    coords, values, _ = benchmark_operators._fixture()
    grid = sv.build_blocks(wp.array(coords, wp.vec3i, device=device), layout)
    field = sv.value_field(grid, wp.array(values, device=device), 4)
    points = np.random.default_rng(807).integers(0, 32, size=(65536, 3), dtype=np.int32)
    return field, wp.array(points, wp.vec3i, device=device)


class StencilNormals:
    """Compute narrow-band normals from a deterministic set of resident probes."""

    params = (["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ["layout", "device"]

    def setup(self, layout, device):
        self.field, self.points = _inputs(layout, device)
        self.normals = wp.empty(len(self.points), wp.vec3, device=device)
        self.time_query(layout, device)
        lengths = np.linalg.norm(self.normals.numpy(), axis=1)
        surface = lengths > 0
        if not 0 < np.count_nonzero(surface) < len(self.points):
            raise ValueError("the probes must contain both surface and empty samples")
        np.testing.assert_allclose(lengths[surface], 1, atol=2e-6)

    def time_query(self, layout, device):
        wp.launch(_normals, len(self.points), [self.field, self.points], [self.normals], device=device)
        wp.synchronize_device(device)


class SurfaceCurvature:
    params = (["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ["layout", "device"]

    def setup(self, layout, device):
        self.field, self.points = _inputs(layout, device)
        self.curves = wp.empty(len(self.points), wp.vec4, device=device)
        self.time_query(layout, device)

    def time_query(self, layout, device):
        wp.launch(_curvature, len(self.points), [self.field, self.points, 1.0e-4], [self.curves], device=device)
        wp.synchronize_device(device)


@wp.kernel
def _interpolate(field: sv.ValueField, points: wp.array[wp.vec3d], values: wp.array[float], slopes: wp.array[wp.vec3d]):
    i = wp.tid()
    value, slope = sv.sample_value_with_grad(field, points[i])
    values[i] = value
    slopes[i] = slope


class TrilinearValueGradient:
    params = (["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ["layout", "device"]

    def setup(self, layout, device):
        self.field, lattice = _inputs(layout, device)
        self.points = wp.array(lattice.numpy() + np.array([0.375, 0.625, 0.25]), wp.vec3d, device=device)
        self.values = wp.empty(len(lattice), float, device=device)
        self.slopes = wp.empty(len(lattice), wp.vec3d, device=device)
        self.time_query(layout, device)

    def time_query(self, layout, device):
        wp.launch(_interpolate, len(self.points), [self.field, self.points], [self.values, self.slopes], device=device)
        wp.synchronize_device(device)


@wp.kernel
def _upwind(field: sv.ValueField, points: wp.array[wp.vec3i], out: wp.array[wp.float64]):
    i = wp.tid()
    p = points[i]
    backward, forward = sv.weno5_derivatives(field, p)
    out[i] = sv.godunov_norm_squared(backward, forward, sv.read_value(field, p) > 0.0)


class WenoDerivatives:
    params = (["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ["layout", "device"]

    def setup(self, layout, device):
        self.field, self.points = _inputs(layout, device)
        self.norms = wp.empty(len(self.points), wp.float64, device=device)
        self.time_godunov_norm(layout, device)

    def time_godunov_norm(self, layout, device):
        wp.launch(_upwind, len(self.points), [self.field, self.points], [self.norms], device=device)
        wp.synchronize_device(device)
