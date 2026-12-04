# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Propagate a loss on a remeshed surface through both mesh conversions."""

import os
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol.examples.fit_surface import _volume


def _surface_volume(vertices, faces, layout):
    sdf = sv.mesh_to_sdf(vertices, faces, 2, layout=layout)
    points, triangles, _ = sv.marching_cubes(sdf.grid, sdf.values)
    total = wp.zeros(1, wp.float64, device=vertices.device, requires_grad=vertices.requires_grad)
    if len(triangles):
        wp.launch(_volume, len(triangles), [points, triangles], [total], device=vertices.device)
    return total, len(triangles)


def _measure(source, faces, layout, device, step):
    # A subvoxel offset avoids coincident faces on the integer lattice.
    offset = np.array([0.139, -0.293, 0.371], np.float32)
    faces = wp.array(faces, wp.vec3i, device=device)
    v = wp.array(source + offset, wp.vec3, device=device, requires_grad=True)
    with wp.Tape() as tape:
        loss, face_count = _surface_volume(v, faces, layout)
    tape.backward(loss)
    value = float(loss.numpy()[0])
    scale_grad = np.sum(v.grad.numpy().astype(float) * source)
    sides = []
    for delta in (-step, step):
        trial = wp.array(source * (1 + delta) + offset, wp.vec3, device=device)
        volume, _ = _surface_volume(trial, faces, layout)
        sides.append(float(volume.numpy()[0]))
    sign = np.sign(value)
    return abs(value), sign * scale_grad, sign * (sides[1] - sides[0]) / (2 * step), face_count


def _source_volume(vertices, faces):
    # Independent signed tetrahedral integral evaluated on the original triangles.
    a, b, c = vertices.astype(float)[faces].transpose(1, 0, 2)
    return abs(np.einsum("ij,ij->i", a, np.cross(b - a, c - a)).sum() / 6)


class TestMeshRoundtrip(unittest.TestCase):
    def test_surface_volume_gradient(self):
        vertices = np.array([[6, 0, 0], [-6, 0, 0], [0, 7, 0], [0, -7, 0], [0, 0, 5], [0, 0, -5]], np.float32)
        faces = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    volume, gradient, difference, count = _measure(vertices, faces, layout, device, 0.0003)
                    self.assertGreater(count, len(faces))
                    self.assertAlmostEqual(volume / _source_volume(vertices, faces), 1, delta=0.09)
                    self.assertGreater(gradient, 0)
                    self.assertAlmostEqual(gradient / difference, 1, delta=0.003)

    @unittest.skipUnless(os.environ.get("SPVOL_STUDY_DATA"), "requires the archived Stanford scans")
    def test_scan_volume_gradients(self):
        root = Path(os.environ["SPVOL_STUDY_DATA"]) / "scans"
        device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        for n in map(int, os.environ.get("SPVOL_SCAN_RESOLUTIONS", "256").split(",")):
            for model in ("armadillo", "buddha", "bunny", "dragon"):
                with self.subTest(resolution=n, model=model):
                    with np.load(root / f"{model}-mesh.npz") as data:
                        vertices, faces = data["vertices"] * np.float32(n), data["faces"]
                    volume, grad, fd, _ = _measure(vertices, faces, "tree", device, 0.15 / n)
                    source = _source_volume(vertices, faces)
                    self.assertAlmostEqual(volume / source, 1.0, delta=0.04)
                    self.assertAlmostEqual(grad / fd, 1.0, delta=0.03)
                    # Uniform scaling of the continuous original gives dV/ds = 3V.
                    self.assertAlmostEqual(grad / (3 * source), 1.0, delta=0.06)
