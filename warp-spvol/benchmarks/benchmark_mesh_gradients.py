# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time building a distance grid and differentiating observations back to a mesh."""

import os

import numpy as np
import warp as wp

import warp_spvol as sv

from .benchmark_geometry import _geometry


@wp.kernel
def _observe_sdf(field: sv.ValueField, points: wp.array[wp.vec3i], samples: wp.array[float]):
    i = wp.tid()
    samples[i] = sv.read_value(field, points[i])


@wp.kernel
def _observe_udf(field: sv.DistanceIndexGrid, points: wp.array[wp.vec3i], samples: wp.array[float]):
    i = wp.tid()
    samples[i] = sv.read_distance(field, points[i])


class MeshDistanceGradients:
    params = (["torus", "armadillo-256", "dragon-512"], ["sdf", "udf"])
    param_names = ["mesh", "field"]
    number = 1

    def setup(self, mesh, field):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        self.vertices, self.faces = _geometry(mesh, self.device)
        self.trainable = wp.clone(self.vertices, requires_grad=True)
        sites = self.vertices.numpy()[self.faces.numpy()[:: max(1, len(self.faces) // 1024)]]
        normals = np.cross(sites[:, 1] - sites[:, 0], sites[:, 2] - sites[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-24)
        points = np.rint(sites.mean(axis=1) + 0.9 * normals).astype(np.int32)
        self.points = wp.array(points, wp.vec3i, device=self.device)
        self.seeds = wp.full(len(points), 1.0 / len(points), dtype=float, device=self.device)
        self.build, self.query = (sv.mesh_to_sdf, _observe_sdf) if field == "sdf" else (sv.mesh_to_udf, _observe_udf)
        expected = self._observe(self.vertices).numpy()
        actual = self._differentiate().numpy()
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)
        grad = self.trainable.grad.numpy()
        if not np.isfinite(grad).all() or not grad.any():
            raise ValueError("input mesh gradients must be finite and nonzero for the fixture")

    def _observe(self, vertices):
        field = self.build(vertices, self.faces, 2)
        samples = wp.empty(len(self.points), float, device=self.device, requires_grad=vertices.requires_grad)
        wp.launch(self.query, len(self.points), [field, self.points], [samples], device=self.device)
        return samples

    def _differentiate(self):
        self.trainable.grad.zero_()
        with wp.Tape() as tape:
            samples = self._observe(self.trainable)
        tape.backward(grads={samples: self.seeds})
        return samples

    def time_forward(self, mesh, field):
        self._observe(self.vertices)
        wp.synchronize_device(self.device)

    def time_forward_backward(self, mesh, field):
        self._differentiate()
        wp.synchronize_device(self.device)
