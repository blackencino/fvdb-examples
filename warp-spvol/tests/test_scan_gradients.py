# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Compare mesh-to-field adjoints on detailed scans to perturbed voxelizations."""

import os
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _signed(field: sv.ValueField, q: wp.array[wp.vec3i], out: wp.array[float]):
    i = wp.tid()
    out[i] = sv.read_value(field, q[i])


@wp.kernel
def _unsigned(field: sv.DistanceIndexGrid, q: wp.array[wp.vec3i], out: wp.array[float]):
    i = wp.tid()
    out[i] = sv.read_distance(field, q[i])


def _evaluate(vertices, faces, points, builder, query):
    field = builder(vertices, faces, 2)
    out = wp.empty(len(points), float, device=vertices.device, requires_grad=vertices.requires_grad)
    wp.launch(query, len(points), [field, points], [out], device=vertices.device)
    return out


@unittest.skipUnless(os.environ.get("SPVOL_STUDY_DATA"), "set SPVOL_STUDY_DATA to the scan fixture directory")
class TestScanGradients(unittest.TestCase):
    def test_mesh_deformation(self):
        root = Path(os.environ["SPVOL_STUDY_DATA"]) / "scans"
        device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        for n in map(int, os.environ.get("SPVOL_SCAN_RESOLUTIONS", "256").split(",")):
            for model in ("armadillo", "buddha", "bunny", "dragon"):
                with np.load(root / f"{model}-mesh.npz") as archive:
                    vertices = archive["vertices"] * np.float32(n)
                    triangles = archive["faces"]
                sites = vertices[triangles[np.linspace(0, len(triangles) - 1, 1024, dtype=int)]]
                normals = np.cross(sites[:, 1] - sites[:, 0], sites[:, 2] - sites[:, 0])
                normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-24)
                q = np.rint(sites.mean(axis=1) + normals * 0.9).astype(np.int32)
                points = wp.array(q, wp.vec3i, device=device)
                f = wp.array(triangles, wp.vec3i, device=device)
                # Smooth but spatially varying deformation, shared by both reconstructions.
                direction = np.cos(vertices[:, [2, 0, 1]] / n * 3.7 + np.array([0.2, -0.5, 0.9])).astype(np.float32)
                for builder, query in ((sv.mesh_to_sdf, _signed), (sv.mesh_to_udf, _unsigned)):
                    with self.subTest(model=model, n=n, builder=builder.__name__):
                        eps = 0.01
                        left, center, right = (
                            _evaluate(
                                wp.array(vertices + step * direction, wp.vec3, device=device), f, points, builder, query
                            ).numpy()
                            for step in (-eps, 0.0, eps)
                        )
                        # Check the smooth branch. Reject discrete sign flips, contact, truncation
                        # and sites whose two one-sided slopes disagree at this step size.
                        lower = (center - left) / eps
                        upper = (right - center) / eps
                        keep = (np.abs(center) > 0.2) & (np.abs(center) < 1.75) & (np.abs(upper - lower) < 0.03)
                        self.assertGreater(keep.sum(), len(q) // 2)
                        # Align seeds with the finite differences to avoid cancellation hiding
                        # errors in the contributions of many independent input triangles.
                        seeds = (np.sign(upper + lower) * keep / keep.sum()).astype(np.float32)
                        v = wp.array(vertices, wp.vec3, device=device, requires_grad=True)
                        with wp.Tape() as tape:
                            out = _evaluate(v, f, points, builder, query)
                        np.testing.assert_allclose(out.numpy(), center, atol=2e-5, rtol=0)
                        tape.backward(grads={out: wp.array(seeds, device=device)})
                        actual = (v.grad.numpy().astype(float) * direction).sum()
                        expected = seeds.astype(float) @ (upper + lower) * 0.5
                        self.assertGreater(expected, 0.1)
                        self.assertAlmostEqual(actual, expected, delta=0.002)
