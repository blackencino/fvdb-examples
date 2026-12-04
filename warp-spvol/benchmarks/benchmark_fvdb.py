# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Optional resident fVDB surface-extraction controls on shared scalar fields."""

import importlib
import os

import numpy as np
import warp as wp

import warp_spvol as sv


def _sphere(points):
    return (np.linalg.norm(points - [0.27, -0.18, 0.16], axis=1) - 20.4).astype(np.float32)


def _fvdb_cuda(device, method):
    if not device.is_cuda:
        raise NotImplementedError("this control uses CUDA")
    try:
        fvdb = importlib.import_module("fvdb")
    except ModuleNotFoundError as error:
        if error.name != "fvdb":
            raise
        raise NotImplementedError("install fVDB in this benchmark environment") from error
    if not hasattr(fvdb.Grid, method):
        raise NotImplementedError(f"the installed fVDB Grid has no {method} method")
    return fvdb


def _oriented_faces(faces):
    start = np.argmin(faces, axis=1)
    faces = np.take_along_axis(faces, (start[:, None] + np.arange(3)) % 3, axis=1)
    return faces[np.lexsort(faces.T[::-1])]


def _canonical(mesh, source):
    points, triangles, endpoints = (
        array.numpy() if isinstance(array, wp.array) else array.detach().cpu().numpy() for array in mesh
    )
    if triangles.min() < 0 or triangles.max() >= len(points):
        raise ValueError("invalid vertex id in extracted mesh")
    a, b = (source[endpoint] for endpoint in endpoints[:, -2:].T)
    diff = np.abs(a - b)
    np.testing.assert_array_equal(diff.sum(axis=1), 1)
    keys = np.column_stack((np.minimum(a, b), np.argmax(diff, axis=1)))
    order = np.lexsort(keys.T[::-1])
    rank = np.empty_like(order)
    rank[order] = np.arange(len(points))
    return keys[order], points[order], _oriented_faces(rank[triangles])


def check_mesh(mesh, source, reference_mesh, reference_source, *, atol=1e-5):
    keys, points, oriented = _canonical(mesh, source)
    expected_keys, expected_points, expected_faces = _canonical(reference_mesh, reference_source)
    np.testing.assert_array_equal(keys, expected_keys)
    np.testing.assert_allclose(points, expected_points, rtol=0, atol=atol)
    np.testing.assert_array_equal(oriented, expected_faces)
    return points


class SurfaceExtraction:
    params = (["tree", "hash", "fvdb"], ["blocks", "active-band"])
    param_names = ["implementation", "storage"]

    def setup(self, implementation, storage):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        if implementation == "fvdb":
            fvdb = _fvdb_cuda(self.device, "marching_cubes")
        # Both extractors receive identical samples and a one-voxel margin around the surface.
        leaves = np.indices((8, 8, 8), dtype=np.int32).reshape(3, -1).T - 4
        middle = leaves * 8 + 3.5
        leaves = leaves[np.abs(np.linalg.norm(middle, axis=1) - 20.4) < 10]
        coords = wp.array(leaves, wp.vec3i, device=self.device)
        layout = "hash" if implementation == "hash" else "tree"
        slots = np.indices((8, 8, 8), dtype=np.int32).reshape(3, -1).T
        source = (leaves[:, None] * 8 + slots).reshape(-1, 3)
        samples = _sphere(source)
        grid = sv.build_blocks(coords, layout)
        expected = sv.marching_cubes(grid, wp.array(samples, device=self.device))
        reference_source = source
        if storage == "active-band":
            keep = np.abs(samples) <= 2
            grid = sv.build_grid(coords, wp.array(keep, device=self.device), layout)
            source, samples = source[keep], samples[keep]
        self.grid = grid
        self.values = wp.array(samples, device=self.device)
        if implementation == "fvdb":
            points = wp.array(source, wp.vec3i, device=self.device)
            wp.synchronize_device(self.device)
            self.native = fvdb.Grid.from_ijk(wp.to_torch(points))
            ordered = self.native.ijk.contiguous()
            source = ordered.cpu().numpy()
            values = wp.array(_sphere(source), device=self.device)
            wp.synchronize_device(self.device)
            self.features = wp.to_torch(values)
        self._check_shape(self._extract(implementation), source, expected, reference_source)
        wp.synchronize_device(self.device)

    @staticmethod
    def _check_shape(mesh, source, reference_mesh, reference_source):
        points = check_mesh(mesh, source, reference_mesh, reference_source)
        radial_error = np.abs(np.linalg.norm(points - [0.27, -0.18, 0.16], axis=1) - 20.4)
        if radial_error.max() > 0.02:
            raise ValueError("incorrect surface coordinates for the input sphere")

    def _extract(self, implementation):
        if implementation == "fvdb":
            return self.native.marching_cubes(self.features)
        return sv.marching_cubes(self.grid, self.values)

    def time_extract(self, implementation, storage):
        self._extract(implementation)
        wp.synchronize_device(self.device)


class UniformDualContour:
    """Mesh the plane x=0.25 across positive and negative sparse leaf boundaries."""

    params = ["tree", "hash", "fvdb"]
    param_names = ["implementation"]

    def setup(self, implementation):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        n = 32
        xyz = np.indices((3, 2 * n + 1, 2 * n + 1), dtype=np.int32).reshape(3, -1).T - np.array(
            [1, n, n], dtype=np.int32
        )
        points = wp.array(xyz, wp.vec3i, device=self.device)
        if implementation == "fvdb":
            fvdb = _fvdb_cuda(self.device, "dual_contour")
            wp.synchronize_device(self.device)
            self.grid = fvdb.Grid.from_ijk(wp.to_torch(points))
            self.values = self.grid.ijk[:, 0].float() - 0.25
        else:
            self.grid = sv.build_from_voxels(points, implementation)
            x = sv.active_voxels(self.grid).numpy()[:, 0]
            self.values = wp.array(x - 0.25, float, device=self.device)
        mesh = self.time_extract(implementation)
        p, faces, normals = (a.numpy() if isinstance(a, wp.array) else a.detach().cpu().numpy() for a in mesh)
        expected = np.indices((2 * n, 2 * n)).reshape(2, -1).T - n + 0.5
        order = np.lexsort(p[:, 1:].T[::-1])
        np.testing.assert_allclose(p[:, 0], 0.25, rtol=0, atol=1e-6)
        np.testing.assert_allclose(p[order, 1:], expected, rtol=0, atol=1e-6)
        np.testing.assert_allclose(normals, np.tile([1, 0, 0], (len(expected), 1)), rtol=0, atol=1e-6)
        vertex = np.arange(len(expected)).reshape(2 * n, 2 * n)
        a, b, c, d = vertex[:-1, :-1], vertex[1:, :-1], vertex[1:, 1:], vertex[:-1, 1:]
        reference = np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)
        if faces.min() < 0 or faces.max() >= len(p):
            raise ValueError("invalid vertex id in extracted dual mesh")
        rank = np.argsort(order)
        np.testing.assert_array_equal(_oriented_faces(rank[faces]), _oriented_faces(reference))

    def time_extract(self, implementation):
        if implementation == "fvdb":
            mesh = self.grid.dual_contour(self.values)
        else:
            mesh = sv.dual_contour(self.grid, self.values)
        wp.synchronize_device(self.device)
        return mesh
