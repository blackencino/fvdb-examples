# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time resident closest points on known triangles or over a complete mesh."""

import ctypes
import os
from pathlib import Path

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _project(
    v: wp.array[wp.vec3],
    f: wp.array[wp.vec3i],
    q: wp.array[wp.vec3],
    output: wp.array[wp.vec3],
    weights: wp.array[wp.vec3],
):
    i = wp.tid()
    tri = f[i]
    c, w = sv.closest_point_on_triangle(q[i], v[tri[0]], v[tri[1]], v[tri[2]])
    output[i] = c
    weights[i] = w


def _scene(model):
    rng = np.random.default_rng(741)
    if model == "random":
        v = rng.standard_normal((3072, 3)).astype(np.float32)
        f = np.arange(len(v), dtype=np.int32).reshape(-1, 3)
    else:
        root = os.environ.get("SPVOL_STUDY_DATA")
        if not root:
            raise NotImplementedError("set SPVOL_STUDY_DATA for Stanford meshes")
        with np.load(Path(root) / "scans" / f"{model}-mesh.npz") as data:
            v = data["vertices"].astype(np.float32) * 256
            f = data["faces"][: int(data["original_face_count"])].astype(np.int32)
    a, b, c = (v[f[:, column]] for column in range(3))
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    uv = rng.uniform(-0.5, 1.5, size=(len(f), 2)).astype(np.float32)
    q = a + uv[:, :1] * ab + uv[:, 1:] * ac + 0.3 * normal
    return v, f, q


class TriangleProjection:
    params = (["random", "armadillo", "buddha", "bunny", "dragon"], ["warp", "nanovdb32", "nanovdb64"])
    param_names = ["mesh", "implementation"]

    def setup(self, mesh, implementation):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        if implementation != "warp" and not os.environ.get("SPVOL_PROXIMITY_CONTROL"):
            raise NotImplementedError("set SPVOL_PROXIMITY_CONTROL to the study's NanoVDB projection control library")
        v, f, q = _scene(mesh)
        a, tri, p = (wp.array(x, dtype=t, device=self.device) for x, t in ((v, wp.vec3), (f, wp.vec3i), (q, wp.vec3)))
        closest, w = wp.empty_like(p), wp.empty_like(p)
        self.args = [a, tri, p, closest, w]
        if implementation == "warp":
            self.run = lambda: wp.launch(_project, len(p), self.args, device=self.device)
        else:
            # The external adapter calls v14 closestPointOnTriangleToPoint
            # with float or double arithmetic. Input/output vectors are float32.
            project = ctypes.CDLL(os.environ["SPVOL_PROXIMITY_CONTROL"]).project_faces
            project.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_void_p]
            stream = wp.get_stream(self.device).cuda_stream if self.device.is_cuda else 0
            args = (self.device.is_cuda, implementation == "nanovdb64", *(a.ptr for a in self.args), len(p), stream)

            def run():
                if project(*args):
                    raise RuntimeError("the NanoVDB projection control reported a CUDA error")

            self.run = run
        self.time_project(mesh, implementation)
        weights = w.numpy()
        positions = closest.numpy()
        valid = np.isfinite(weights).all(1) & np.isfinite(positions).all(1)
        self.nonfinite = len(p) - int(np.count_nonzero(valid))
        if implementation == "warp" and self.nonfinite:
            raise ValueError("a finite triangle produced a nonfinite projection")
        np.testing.assert_allclose(weights[valid].sum(1), 1, atol=1e-7)
        np.testing.assert_allclose(
            positions[valid], (v[f[valid]] * weights[valid, :, None]).sum(1), atol=3e-5, rtol=1e-6
        )

    def time_project(self, mesh, implementation):
        self.run()
        wp.synchronize_device(self.device)

    def track_nonfinite_queries(self, mesh, implementation):
        return self.nonfinite


class ClosestMeshPoints:
    def setup(self):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        v, f, q = _scene("random")
        self.v = wp.array(v, wp.vec3, device=self.device)
        self.f = wp.array(f, wp.vec3i, device=self.device)
        self.q = wp.array(q[:64], wp.vec3, device=self.device)
        position, faces, weights = sv.mesh_closest_points(self.v, self.f, self.q)
        np.testing.assert_allclose(
            position.numpy(), (v[f[faces.numpy()]] * weights.numpy()[:, :, None]).sum(1), atol=5e-7
        )

    def time_closest_points(self):
        sv.mesh_closest_points(self.v, self.f, self.q)
        wp.synchronize_device(self.device)
