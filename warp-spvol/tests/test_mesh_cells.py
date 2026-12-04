# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import itertools
import unittest
from fractions import Fraction

import numpy as np
import warp as wp

import warp_spvol as sv


def _clip(polygon, axis, bound, side):
    out = []
    for p, q in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        a, b = side * (p[axis] - bound), side * (q[axis] - bound)
        if a >= 0:
            out.append(p)
        if a * b < 0:
            t = a / (a - b)
            out.append(tuple(x + t * (y - x) for x, y in zip(p, q, strict=True)))
    return out


def _reference(vertices, faces):
    """Clip triangles to six rational half-spaces independently of the separating-axis implementation."""
    out = set()
    for triangle in vertices[faces]:
        lo = np.ceil(triangle.astype(np.float64).min(axis=0) - 0.5).astype(np.int64)
        hi = np.floor(triangle.astype(np.float64).max(axis=0) + 0.5).astype(np.int64)
        poly = [tuple(Fraction(float(x)) for x in point) for point in triangle]
        for point in itertools.product(*(range(a, b + 1) for a, b in zip(lo, hi, strict=True))):
            piece = poly
            for axis, center in enumerate(point):
                piece = _clip(piece, axis, Fraction(2 * center - 1, 2), 1)
                piece = _clip(piece, axis, Fraction(2 * center + 1, 2), -1)
            if piece:
                out.add(point)
    return out


class TestMeshCells(unittest.TestCase):
    def test_faces_edges_points_and_disconnected_components(self):
        rng = np.random.default_rng(53)
        triangles = rng.uniform(-3, 3, (7, 3, 3)).astype(np.float32)
        point = np.tile([0.5, 0.5, 0.5], (3, 1))
        data = np.concatenate(
            [
                triangles,
                [point, point + 2**20],
                [[[-2.5, 0.5, 0.5], [1.5, 0.5, 0.5], [0.5, 0.5, 0.5]]],
                [[[0.5, -2, 1], [0.5, 3, -1], [0.5, -1, -2]]],
                [[[1.25, 0.0, 0.50000006], [1.25, 0.25, 0.50000006], [1.5, 0, 0.50000006]]],
            ]
        ).astype(np.float32)
        faces = np.arange(data.size // 3, dtype=np.int32).reshape(-1, 3)
        vertices = data.reshape(-1, 3)
        expected = _reference(vertices, faces)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    tris = np.concatenate([faces, faces[::-1, ::-1]])
                    g = sv.mesh_to_grid(
                        wp.array(vertices, wp.vec3, device=device),
                        wp.array(tris, wp.vec3i, device=device),
                        layout=layout,
                    )
                    self.assertEqual(set(map(tuple, sv.active_voxels(g).numpy())), expected)
                    # A point on a voxel corner intersects all eight closed cells.
                    p = wp.array(point, wp.vec3, device=device)
                    tri = wp.array([[0, 1, 2]], wp.vec3i, device=device)
                    self.assertEqual(sv.mesh_to_grid(p, tri, layout=layout).active_count, 8)

    def test_capacity_and_indices(self):
        for device in wp.get_devices():
            f = wp.array([[0, 1, 2]], wp.vec3i, device=device)
            invalid = [
                [[0, 0, 0]],
                [[0, 0, 0], [np.nan, 0, 0], [0, 1, 0]],
                [[0, 0, 0], [2**31, 0, 0], [1, 0, 0]],
                [[0, 0, 0], [2048, 2048, 0], [0, 0, 2048]],
            ]
            for v in invalid:
                with self.assertRaises(ValueError):
                    sv.mesh_to_grid(wp.array(v, wp.vec3, device=device), f)
            g = sv.mesh_to_grid(wp.empty(0, wp.vec3, device=device), wp.empty(0, wp.vec3i, device=device))
            self.assertEqual(g.active_count, 0)
