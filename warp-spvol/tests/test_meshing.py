# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

from warp_spvol._src.field import index_map
from warp_spvol._src.grid import build_blocks, build_from_voxels, build_grid
from warp_spvol._src.meshing import marching_cubes


@wp.kernel
def _x_coordinate(vertices: wp.array[wp.vec3], index: int, loss: wp.array[float]):
    loss[0] = vertices[index][0]


class TestMarchingCubes(unittest.TestCase):
    def test_shared_vertices_on_sparse_boundary(self):
        # The last y and z planes own edges of cubes whose positive neighbors are absent.
        scalar = np.indices((8, 8, 8), dtype=np.float32)[0].ravel() - 3.25
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=str(device), layout=layout):
                    grid = build_blocks(wp.array([[-1, 0, 1]], dtype=wp.vec3i, device=device), layout)
                    values = wp.array(scalar, device=device, requires_grad=True)
                    loss = wp.empty(1, float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        vertices, faces, keys = marching_cubes(grid, values)
                        wp.launch(_x_coordinate, 1, [vertices, 63], [loss], device=device)
                    pts, tris, endpoints = vertices.numpy(), faces.numpy(), keys.numpy()
                    self.assertEqual(tris.shape, (98, 3))
                    self.assertEqual(pts.shape, (64, 3))
                    np.testing.assert_array_equal(np.unique(tris), np.arange(64))
                    np.testing.assert_allclose(pts[:, 0], -4.75)
                    np.testing.assert_array_equal(endpoints[:, 1] - endpoints[:, 0], 64)
                    self.assertEqual(len(np.unique(pts[:, 1:], axis=0)), 64)
                    _, counts = np.unique(np.sort(tris, axis=1), axis=0, return_counts=True)
                    self.assertTrue(np.all(counts == 1))

                    tape.backward(loss)
                    a, b = endpoints[-1]
                    gradient = np.zeros_like(scalar)
                    gradient[a], gradient[b] = -0.75, -0.25
                    np.testing.assert_allclose(values.grad.numpy(), gradient, atol=1.0e-6)
                    measured = []
                    for delta in (-1.0e-2, 1.0e-2):
                        trial = scalar.copy()
                        trial[a] += delta
                        verts, _, _ = marching_cubes(grid, wp.array(trial, device=device))
                        measured.append(verts.numpy()[-1, 0])
                    self.assertAlmostEqual(float((measured[1] - measured[0]) / 0.02), gradient[a], delta=3.0e-4)

    def test_masked_cells_and_aliased_features(self):
        # The x-crossing straddles the negative leaf seam. An inactive sample
        # removes four cells, while an isolated active sample owns no surface.
        leaves = np.array([[-1, 0, 0], [0, 0, 0]], dtype=np.int32)
        offsets = np.indices((8, 8, 8)).reshape(3, -1).T
        p = (leaves[:, None] * 8 + offsets).reshape(-1, 3)
        x, y, z = p.T
        mask = (x >= -1) & (x <= 0) & (y >= 1) & (y <= 4) & (z >= 2) & (z <= 4)
        mask[(x == 0) & (y == 2) & (z == 3)] = False
        mask[(x == 2) & (y == 0) & (z == 0)] = True
        active = p[mask]
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=str(device), layout=layout):
                    grid = build_grid(wp.array(leaves, wp.vec3i, device=device), wp.array(mask, device=device), layout)
                    rows = np.where(active[:, 0] == -1, 1, 0).astype(np.int32)
                    view = index_map(grid, 0, wp.array(rows, device=device))
                    features = wp.array([3.0, -1.0], float, device=device, requires_grad=True)
                    loss = wp.empty(1, float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        vertices, faces, keys = marching_cubes(view, features)
                        wp.launch(_x_coordinate, 1, [vertices, 0], [loss], device=device)
                    tape.backward(loss)
                    expected = {(-0.75, yy, zz) for yy in (3, 4) for zz in (2, 3, 4)}
                    self.assertEqual(set(map(tuple, vertices.numpy())), expected)
                    self.assertEqual(faces.shape, (4,))
                    self.assertEqual(len(set(faces.numpy().ravel())), 6)
                    a, b = (active[k] for k in keys.numpy().T)
                    np.testing.assert_array_equal(a[:, 1:], b[:, 1:])
                    np.testing.assert_array_equal(a[:, 0], -1)
                    np.testing.assert_array_equal(b[:, 0], 0)
                    np.testing.assert_allclose(features.grad.numpy(), [-1 / 16, -3 / 16])
                    scalar = wp.array(features.numpy()[rows], device=device)
                    for actual, reference in zip(marching_cubes(grid, scalar), (vertices, faces, keys), strict=True):
                        np.testing.assert_array_equal(actual.numpy(), reference.numpy())

    def test_crossings_are_invariant_to_field_scale(self):
        x = np.indices((8, 8, 8))[0].ravel()
        for device in wp.get_devices():
            grid = build_blocks(wp.zeros(1, wp.vec3i, device=device))
            for scale in (1.0, 1e-8, 2e38):
                with self.subTest(device=str(device), scale=scale):
                    data = np.where(x < 4, -scale, scale).astype(np.float32)
                    values = wp.array(data, device=device, requires_grad=True)
                    loss = wp.zeros(1, float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        vertices, _, endpoints = marching_cubes(grid, values)
                        wp.launch(_x_coordinate, 1, [vertices, 0], [loss], device=device)
                    np.testing.assert_array_equal(vertices.numpy()[:, 0], 3.5)
                    if scale <= 1:
                        tape.backward(loss)
                        np.testing.assert_allclose(values.grad.numpy()[endpoints.numpy()[0]], -0.25 / scale, rtol=2e-6)

    def test_empty_and_incomplete_topology(self):
        for device in wp.get_devices():
            grid = build_blocks(wp.empty(0, wp.vec3i, device=device))
            empty = wp.empty(0, float, device=device)
            self.assertTrue(all(len(a) == 0 for a in marching_cubes(grid, empty)))
            with self.assertRaisesRegex(TypeError, "Grid or IndexMap"):
                marching_cubes(None, empty)
            with self.assertRaisesRegex(ValueError, "too short"):
                marching_cubes(index_map(grid, 0), empty)
            grid = build_blocks(wp.zeros(1, wp.vec3i, device=device))
            self.assertTrue(all(len(a) == 0 for a in marching_cubes(grid, wp.ones(512, float, device=device))))
            grid = build_from_voxels(wp.zeros(1, wp.vec3i, device=device))
            with self.assertRaisesRegex(ValueError, "per active voxel"):
                marching_cubes(grid, wp.zeros(512, float, device=device))
