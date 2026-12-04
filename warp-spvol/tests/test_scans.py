# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Replay optional resident Stanford and Hairball fixtures against saved study controls."""

import os
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import warp_spvol as sv

_MODELS = ("armadillo", "buddha", "bunny", "dragon")


@wp.kernel(enable_backward=False)
def _unsigned_sites(
    field: sv.DistanceIndexGrid, points: wp.array[wp.vec3i], rows: wp.array[wp.int64], values: wp.array[float]
):
    i = wp.tid()
    rows[i] = sv.distance_index(field, points[i])
    values[i] = sv.read_distance(field, points[i])


@wp.kernel(enable_backward=False)
def _signed_sites(field: sv.ValueField, points: wp.array[wp.vec3i], values: wp.array[float]):
    i = wp.tid()
    values[i] = sv.read_value(field, points[i])


def _evaluate(field, points):
    device = field.leaf_coords.device if hasattr(field, "leaf_offsets") else field.grid.leaf_coords.device
    p = wp.array(points, dtype=wp.vec3i, device=device)
    result = wp.empty(len(p), float, device=device)
    if hasattr(field, "leaf_offsets"):
        rows = wp.empty(len(p), wp.int64, device=device)
        wp.launch(_unsigned_sites, len(p), [field, p], [rows, result], device=device)
        return result.numpy(), rows.numpy()
    wp.launch(_signed_sites, len(p), [field, p], [result], device=device)
    return result.numpy(), None


@unittest.skipUnless(os.environ.get("SPVOL_STUDY_DATA"), "set SPVOL_STUDY_DATA to the study fixture directory")
class TestScanReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["SPVOL_STUDY_DATA"])
        cls.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        cls.sizes = tuple(map(int, os.environ.get("SPVOL_SCAN_RESOLUTIONS", "256,512").split(",")))

    def test_canonical_surfaces(self):
        for n in self.sizes:
            for model in _MODELS:
                name = f"{model}-{n}.npz"
                with np.load(self.root / "scans" / name) as data:
                    leaves = data["coords"]
                    samples = data["values"].reshape(-1)
                    coords = wp.array(leaves, dtype=wp.vec3i, device=self.device)
                    phi = wp.array(samples, dtype=float, device=self.device)
                # Stored shared-edge meshes were independently cross-checked against fVDB's
                # oriented triangles. Face and vertex ordering are fixed by the input leaf order.
                with np.load(self.root / "scans/surfaces" / name) as reference:
                    expected_v, expected_f = reference["vertices"], reference["faces"]
                for layout in ("hash", "tree"):
                    with self.subTest(model=model, n=n, layout=layout):
                        grid = sv.build_blocks(coords, layout)
                        v, f, _ = sv.marching_cubes(grid, phi, snap_tolerance=1e-5)
                        np.testing.assert_array_equal(f.numpy(), expected_f)
                        np.testing.assert_allclose(v.numpy(), expected_v, atol=1.0e-5, rtol=0)
                        # The default uses unsnapped linear interpolation. Check against
                        # independent float64 geometry and the same canonical oriented faces.
                        verts, faces, endpoints = sv.marching_cubes(grid, phi)
                        np.testing.assert_array_equal(faces.numpy(), expected_f)
                        a, b = endpoints.numpy().T
                        p = leaves[a >> 9] * 8 + np.stack(((a >> 6) & 7, (a >> 3) & 7, a & 7), axis=1)
                        q = leaves[b >> 9] * 8 + np.stack(((b >> 6) & 7, (b >> 3) & 7, b & 7), axis=1)
                        t = samples[a].astype(float) / (samples[a].astype(float) - samples[b])
                        target = p.astype("f4") + (q - p).astype("f4") * t.astype("f4")[:, None]
                        np.testing.assert_array_equal(verts.numpy(), target)

    def _check_native_field(self, field, path, n):
        side = n // 8
        slots = np.indices((8, 8, 8), dtype=np.int32).reshape(3, -1).T
        coords = field.leaf_coords if hasattr(field, "leaf_offsets") else field.grid.leaf_coords
        with np.load(path) as ref:
            native_coords, values, masks, signs = (ref[k] for k in ("coords", "values", "masks", "signs"))
        index = np.full((side,) * 3, -1, dtype=np.int32)
        index[tuple((native_coords + side // 2).T)] = np.arange(len(native_coords))
        union = np.unique(np.concatenate((native_coords, coords.numpy())), axis=0)
        for chunk in np.array_split(union, max(1, len(union) // 1024)):
            p = (8 * chunk[:, None, :] + slots).reshape(-1, 3)
            actual, rows = _evaluate(field, p)
            lookup = tuple((chunk + side // 2).T)
            ids = index[lookup]
            expected = np.repeat((2 * signs.reshape(index.shape)[lookup])[:, None], 512, axis=1).astype("f4")
            stored = ids >= 0
            expected[stored] = values[ids[stored]]
            np.testing.assert_allclose(actual, expected.ravel(), rtol=0, atol=1.0e-4)
            if rows is not None:
                active = np.zeros_like(expected, dtype=bool)
                active[stored] = masks[ids[stored]]
                interior = expected.ravel() < 2 - 1.0e-4
                np.testing.assert_array_equal((rows > 0)[interior], active.ravel()[interior])
        # Remaining leaves are constant on both sides. Check every such
        # tile to catch lost signs in large unallocated interior regions.
        index[tuple((union + side // 2).T)] = 0
        missing = np.argwhere(index < 0)
        q = ((missing - side // 2) * 8 + 4).astype(np.int32)
        actual, rows = _evaluate(field, q)
        np.testing.assert_array_equal(actual, 2 * signs.reshape(index.shape)[tuple(missing.T)])
        if rows is not None:
            self.assertFalse(rows.any())

    def test_nanovdb_distance_fields(self):
        for n in self.sizes:
            for model in _MODELS:
                with np.load(self.root / "scans" / f"{model}-mesh.npz") as mesh:
                    vertices = wp.array(mesh["vertices"] * n, dtype=wp.vec3, device=self.device)
                    faces = wp.array(mesh["faces"], dtype=wp.vec3i, device=self.device)
                for mode, builder in (("sdf", sv.mesh_to_sdf), ("udf", sv.mesh_to_udf)):
                    with self.subTest(model=model, resolution=n, mode=mode):
                        path = self.root / "scratch/mesh-field-native" / f"{model}-{n}-{mode}.npz"
                        self._check_native_field(builder(vertices, faces, 2), path, n)

    def test_open_mesh_unsigned_distance(self):
        root = self.root / "scratch/mesh-field-native"
        for n in self.sizes:
            models = ["bunny-open", "dragon-open"]
            if n == 256:
                models.append("bunny-open-reversed")
            for model in models:
                with self.subTest(model=model, resolution=n):
                    prefix = f"{model}-{n}"
                    v = np.fromfile(root / f"{prefix}-vertices.f32", dtype="<f4").reshape(-1, 3)
                    f = np.fromfile(root / f"{prefix}-faces.i32", dtype="<i4").reshape(-1, 3)
                    vertices = wp.array(v, wp.vec3, device=self.device)
                    faces = wp.array(f, wp.vec3i, device=self.device)
                    self._check_native_field(sv.mesh_to_udf(vertices, faces, 2), root / f"{prefix}-udf.npz", n)

    @unittest.skipUnless(os.environ.get("SPVOL_HAIRBALL_PITCH"), "set SPVOL_HAIRBALL_PITCH to 0.003 or 0.001")
    def test_native_hairball(self):
        pitch = float(os.environ["SPVOL_HAIRBALL_PITCH"])
        self.assertIn(pitch, (0.003, 0.001))
        tag = "h001" if pitch == 0.001 else "h003"
        root = self.root
        vertices = np.load(root / "scans/original/hairball-vertices.npy") / np.float32(pitch)
        with np.load(root / "scans/hairball-mesh.npz") as mesh:
            triangles = wp.array(mesh["faces"], dtype=wp.vec3i, device=self.device)
        field = sv.mesh_to_udf(wp.array(vertices, dtype=wp.vec3, device=self.device), triangles, 2)
        # Full mask comparisons against the archived float32 build isolated every
        # changed voxel. Independent float64 triangle distances adjudicated each
        # change. These populations use the closed distance band at both pitches.
        expected_population = {"h003": 1_026_187_458, "h001": 9_879_794_576}
        self.assertEqual(int(field.active_count), expected_population[tag])
        # Historical native and Warp builds also disagreed on 6,181 and 192,091
        # sites respectively. Test each site against the independent geometry.
        fine = "fine-" if tag == "h001" else ""
        disputed = root / "results" / f"mesh-field-hairball-{fine}disputed-masks.npz"
        with np.load(disputed) as ref:
            _, rows = _evaluate(field, ref["ijk"])
            np.testing.assert_array_equal(rows > 0, ref["float64_distance"] <= 2.0)
        # h001 uses the study's wide-index corrected NanoVDB build.
        with np.load(root / "scratch/mesh-field-native" / f"hairball-{tag}-probe-results.npz") as ref:
            actual, rows = _evaluate(field, ref["ijk"])
            np.testing.assert_array_equal(rows > 0, ref["masks"] != 0)
            np.testing.assert_allclose(actual, ref["values"], rtol=0, atol=0.003)
        if pitch == 0.001:
            self.assertGreater(rows.max(), 2**32)
