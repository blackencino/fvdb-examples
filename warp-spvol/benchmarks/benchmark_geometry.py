# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time resident mesh conversions, with optional Stanford scans and native controls."""

import os
import subprocess
from pathlib import Path

import numpy as np
import warp as wp

import warp_spvol as sv


def _study_root():
    root = os.environ.get("SPVOL_STUDY_DATA")
    if not root:
        raise NotImplementedError("set SPVOL_STUDY_DATA to use the archived scans")
    return Path(root)


def _torus():
    u, v = np.indices((128, 32), dtype=np.float64)
    theta, phi = u * (2 * np.pi / 128), v * (2 * np.pi / 32)
    ring = 35 + 9 * np.cos(phi)
    vertices = np.stack((ring * np.cos(theta), ring * np.sin(theta), 9 * np.sin(phi)), axis=-1)
    a = np.arange(128 * 32, dtype=np.int32).reshape(128, 32)
    b, d = np.roll(a, -1, axis=0), np.roll(a, -1, axis=1)
    c = np.roll(b, -1, axis=1)
    faces = np.stack((a, b, c, a, c, d), axis=-1)
    return vertices.astype("f4").reshape(-1, 3), faces.reshape(-1, 3)


def _geometry(model, device):
    if model == "torus":
        vertices, faces = _torus()
    else:
        name, n = model.split("-")
        with np.load(_study_root() / "scans" / f"{name}-mesh.npz") as data:
            vertices, faces = data["vertices"] * int(n), data["faces"]
    return wp.array(vertices, dtype=wp.vec3, device=device), wp.array(faces, dtype=wp.vec3i, device=device)


_SCANS = [f"{model}-{n}" for model in ("armadillo", "buddha", "bunny", "dragon") for n in (256, 512, 1024)]


class Geometry:
    params = (["torus", *_SCANS], ["tree", "hash"])
    param_names = ["model", "layout"]
    number = 1

    def setup(self, model, layout):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        self.vertices, self.faces = _geometry(model, self.device)
        wp.synchronize_device(self.device)

    def time_mesh_to_udf(self, model, layout):
        field = sv.mesh_to_udf(self.vertices, self.faces, 2, layout=layout)
        wp.synchronize_device(self.device)
        return field

    def time_mesh_to_sdf(self, model, layout):
        field = sv.mesh_to_sdf(self.vertices, self.faces, 2, layout=layout)
        wp.synchronize_device(self.device)
        return field


class _SurfaceExtraction:
    params = Geometry.params
    param_names = Geometry.param_names
    number = 1

    def setup(self, model, layout):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        if model == "torus":
            vertices, faces = _geometry(model, self.device)
            field = sv.mesh_to_sdf(vertices, faces, 2, layout=layout)
            self.grid, self.values = field.grid, field.values
        else:
            with np.load(_study_root() / "scans" / f"{model}.npz") as data:
                self.grid = sv.build_blocks(wp.array(data["coords"], dtype=wp.vec3i, device=self.device), layout)
                self.values = wp.array(data["values"].ravel(), dtype=float, device=self.device)
        wp.synchronize_device(self.device)


class MarchingCubes(_SurfaceExtraction):
    def time_marching_cubes(self, model, layout):
        mesh = sv.marching_cubes(self.grid, self.values)
        wp.synchronize_device(self.device)
        return mesh


class DualContour(_SurfaceExtraction):
    def time_dual_contour(self, model, layout):
        mesh = sv.dual_contour(self.grid, self.values)
        wp.synchronize_device(self.device)
        return mesh


class DisconnectedUDF:
    """Voxelize two meshes separated by 16,384 voxels along all three axes."""

    params = (["torus", "bunny-armadillo"], ["tree", "hash"])
    param_names = ["pair", "layout"]
    number = 1

    def setup(self, pair, layout):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        models = ("torus", "torus") if pair == "torus" else ("bunny-256", "armadillo-256")
        positions, triangles, components = [], [], []
        start = 0
        for model, offset in zip(models, (-8192, 8192), strict=True):
            vertices, faces = _geometry(model, "cpu")
            xyz = vertices.numpy() + offset
            positions.append(xyz)
            triangles.append(faces.numpy() + start)
            start += len(vertices)
            components.append(
                sv.mesh_to_udf(wp.array(xyz, wp.vec3, device=self.device), faces.to(self.device), 2, layout=layout)
            )
        self.vertices = wp.array(np.concatenate(positions), wp.vec3, device=self.device)
        self.faces = wp.array(np.concatenate(triangles), wp.vec3i, device=self.device)
        field = self.time_mesh_to_udf(pair, layout)
        np.testing.assert_array_equal(
            field.leaf_coords.numpy(), np.concatenate([f.leaf_coords.numpy() for f in components])
        )
        np.testing.assert_array_equal(field.masks.numpy(), np.concatenate([f.masks.numpy() for f in components]))
        np.testing.assert_array_equal(
            field.values.numpy().ravel()[1 : field.active_count + 1],
            np.concatenate([f.values.numpy().ravel()[1 : f.active_count + 1] for f in components]),
        )

    def time_mesh_to_udf(self, pair, layout):
        field = sv.mesh_to_udf(self.vertices, self.faces, 2, layout=layout)
        wp.synchronize_device(self.device)
        return field


class NativeMeshToGrid:
    """Run NanoVDB 14's study driver and read its synchronized resident build time."""

    params = (_SCANS, ["sdf", "udf"])
    param_names = ["model", "field"]

    def setup(self, model, field):
        driver = os.environ.get("SPVOL_NANOVDB_DRIVER")
        if not driver:
            raise NotImplementedError("set SPVOL_NANOVDB_DRIVER to the study mesh_field_native executable")
        device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        if not device.is_cuda or device.ordinal != 0:
            raise NotImplementedError("the study CUDA driver runs on the first visible GPU")
        raw = _study_root() / "scratch/mesh-field-native"
        self.argv = [
            driver,
            raw / f"{model}-vertices.f32",
            raw / f"{model}-faces.i32",
            model.split("-")[1],
            "2",
            field,
            "5",
            os.devnull,
        ]

    def track_resident_build_ms(self, model, field):
        # Each trial starts after mesh upload and stops before validation/export.
        done = subprocess.run(self.argv, capture_output=True, text=True, check=True)
        records = [line.split() for line in done.stdout.splitlines() if line.startswith("TRIAL ")]
        if [int(row[1]) for row in records] != list(range(-1, 5)):
            raise ValueError("unexpected NanoVDB timing output")
        return float(np.median([float(row[2]) for row in records[1:]]))

    track_resident_build_ms.unit = "ms"


class Hairball:
    """Build large paged UDFs on a GPU. The fine pitch has over 9.8 billion active voxels."""

    params = [0.003, 0.001]
    param_names = ["voxel_pitch"]
    number = 1
    repeat = 3
    timeout = 300

    def setup(self, pitch):
        if float(os.environ.get("SPVOL_HAIRBALL_PITCH") or 0) != pitch:
            raise NotImplementedError("set SPVOL_HAIRBALL_PITCH to the scale to benchmark")
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        if not self.device.is_cuda:
            raise NotImplementedError("the Hairball stress fixture requires a large-memory CUDA device")
        root = _study_root()
        v = np.load(root / "scans/original/hairball-vertices.npy") / np.float32(pitch)
        with np.load(root / "scans/hairball-mesh.npz") as mesh:
            self.faces = wp.array(mesh["faces"], dtype=wp.vec3i, device=self.device)
        self.vertices = wp.array(v, dtype=wp.vec3, device=self.device)
        wp.synchronize_device(self.device)

    def time_mesh_to_udf(self, pitch):
        field = sv.mesh_to_udf(self.vertices, self.faces, 2)
        wp.synchronize_device(self.device)
        return field
