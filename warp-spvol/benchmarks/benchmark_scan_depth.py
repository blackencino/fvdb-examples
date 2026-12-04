# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct an observed TSDF from perspective depths and evaluate withheld cameras.

The source ray passes through (column + 0.5, row + 0.5). Depth measures
camera Z in voxel units. A zero denotes a miss. Native fVDB needs explicit
zero confidence for those missing depths. Warp handles them directly. Both
fusion implementations unproject integer pixels for band allocation. Warp uses floor for
projected voxel lookup and native fVDB truncates towards zero. In a clipped
silhouette this can assign an extra measurement just beyond an image border.
Unknown TSDF samples are removed before meshing. Timings include all 18
resident fusion updates and extraction. Source rendering, held-out rendering,
and score computation take place in setup.
"""

import importlib
import os
from pathlib import Path

import numpy as np
import warp as wp

import warp_spvol as sv

SCANS = ("armadillo", "buddha", "bunny", "dragon")


@wp.kernel(enable_backward=False)
def _depth(mesh: wp.uint64, pose: wp.mat44, focal: float, image: wp.array2d[float]):
    row, col = wp.tid()
    u = (float(col) + 0.5 - 0.5 * float(image.shape[1])) / focal
    v = (float(row) + 0.5 - 0.5 * float(image.shape[0])) / focal
    ray = wp.normalize(wp.vec3(u, v, 1.0))
    origin = wp.transform_point(pose, wp.vec3(0.0))
    direction = wp.transform_vector(pose, ray)
    hit = wp.mesh_query_ray(mesh, origin, direction, 1.0e10)
    image[row, col] = wp.where(hit.result, hit.t * ray[2], 0.0)


def _render(mesh, poses, resolution, focal):
    images = []
    for pose in poses:
        image = wp.empty((resolution, resolution), dtype=float, device=mesh.points.device)
        wp.launch(_depth, image.shape, [mesh.id, wp.mat44(pose), focal], [image], device=image.device)
        images.append(image)
    return images


def _poses(resolution, views):
    # Interleave the evaluation poses by latitude, with a golden-angle azimuth.
    golden = np.pi * (3 - np.sqrt(5))
    train, held = [], []
    for i in range(views):
        z = 1 - 2 * (i + 0.5) / views
        radial = np.sqrt(1 - z * z)
        axis = np.array([radial * np.cos(i * golden), radial * np.sin(i * golden), z])
        # Stanford's models use Y-up. Image rows increase down the image.
        right = np.cross(axis, [0, 1, 0])
        right /= np.linalg.norm(right)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((right, np.cross(axis, right), axis))
        pose[:3, 3] = -axis * (1.7 * resolution)
        (held if i % 4 == 1 else train).append(pose)
    return train, held


class DepthViews:
    """Resident input depths, with the held-out camera poses and independent targets."""

    def __init__(self, vertices, faces, resolution, device, views=24):
        self.device = wp.get_device(device)
        self.resolution = resolution
        self.focal = 1.6 * resolution
        self.intrinsics = np.array(
            [[self.focal, 0, resolution / 2], [0, self.focal, resolution / 2], [0, 0, 1]], dtype=np.float64
        )
        source = wp.Mesh(
            points=wp.array(vertices, wp.vec3, device=device), indices=wp.array(faces.ravel(), wp.int32, device=device)
        )
        train, self.held = _poses(resolution, views)
        self.train = list(zip(train, _render(source, train, resolution, self.focal), strict=True))
        self.targets = np.stack([d.numpy() for d in _render(source, self.held, resolution, self.focal)])

    @classmethod
    def from_scan(cls, model, resolution, device):
        root = os.environ.get("SPVOL_STUDY_DATA")
        if not root:
            raise NotImplementedError("set SPVOL_STUDY_DATA to use the archived Stanford triangles")
        with np.load(Path(root) / "scans" / f"{model}-mesh.npz") as data:
            # Omit the study's planar closing triangles on the original open scans.
            return cls(
                data["vertices"] * resolution, data["faces"][: int(data["original_face_count"])], resolution, device
            )

    def render(self, vertices, faces):
        mesh = wp.Mesh(points=vertices, indices=faces.view(wp.int32).flatten())
        return np.stack([d.numpy() for d in _render(mesh, self.held, self.resolution, self.focal)])


@wp.kernel(enable_backward=False)
def _observed(weight: wp.array[float], keep: wp.array[bool]):
    i = wp.tid()
    keep[i] = weight[i] > 0.0


class Reconstruction:
    """Fuse identical resident training images, then extract only cells with eight observed corners."""

    def __init__(self, data, implementation):
        self.device = data.device
        self.native = implementation == "fvdb"
        if self.native:
            if not self.device.is_cuda:
                raise NotImplementedError("fVDB TSDF fusion requires CUDA")
            try:
                fvdb = importlib.import_module("fvdb")
            except ModuleNotFoundError as error:
                if error.name != "fvdb":
                    raise
                raise NotImplementedError("install fVDB to run the native control") from error
            torch = importlib.import_module("torch")

            def tensor(a):
                return torch.as_tensor(a, dtype=torch.float32, device=self.device.alias)

            self.empty = fvdb.Grid.from_ijk(torch.empty((0, 3), dtype=torch.int32, device=self.device.alias))
            self.zero = tensor([])
            self.k = tensor(data.intrinsics)[None]
            self.train = []
            for pose, image in data.train:
                depth = wp.to_torch(image)[None]
                self.train.append((tensor(pose)[None], depth, (depth > 0).float()))
        else:
            self.empty = sv.build_from_voxels(wp.empty(0, wp.vec3i, device=self.device), layout=implementation)
            self.zero = wp.empty(0, float, device=self.device)
            self.k = data.intrinsics
            self.train = [(np.linalg.inv(p), d, None) for p, d in data.train]
        wp.synchronize_device(self.device)

    def run(self):
        grid, values, weights = self.empty, self.zero, self.zero
        for pose, depth, confidence in self.train:
            if self.native:
                grid, values, weights = grid.integrate_tsdf(2.5, self.k, pose, values, weights, depth, confidence)
            else:
                grid, values, weights = sv.integrate_depth_map(
                    grid, values, weights, depth, voxel_to_camera=pose, intrinsics=self.k, truncation=2.5
                )
        if self.native:
            # Native also allocates around the camera for zero-depth misses. Its
            # weight-zero voxels are unknown, including those on the outer band.
            known = grid.pruned_grid(weights.reshape(-1) > 0)
            samples = values[grid.ijk_to_index(known.ijk).long()]
            verts, faces, _ = known.marching_cubes(samples)
            vertices = wp.from_torch(verts.contiguous(), dtype=wp.vec3)
            triangles = wp.from_torch(faces.int().contiguous(), dtype=wp.vec3i)
            wp.synchronize_device(self.device)
        else:
            keep = wp.empty(grid.active_count, bool, device=self.device)
            wp.launch(_observed, len(keep), [weights], [keep], device=self.device)
            known = sv.prune_topology(grid, keep)
            samples = sv.inject_features(sv.index_map(grid, 0), values, known)
            vertices, triangles, _ = sv.marching_cubes(known, samples, snap_tolerance=1e-5)
        return grid, known, samples, vertices, triangles


def scores(reference, prediction):
    """Measure silhouette recall, precision, and camera-z errors in voxel units over common hits."""
    target, output = reference > 0, prediction > 0
    if not np.isfinite(prediction).all() or np.any(prediction < 0):
        raise ValueError("the reconstructed mesh produced invalid camera depths")
    common = target & output
    if not common.any():
        raise ValueError("no shared held-out silhouette")
    med, p95 = np.percentile(np.abs(reference[common] - prediction[common]), [50, 95])
    return {"recall": common.sum() / target.sum(), "precision": common.sum() / output.sum(), "median": med, "p95": p95}


class HeldOutReconstruction:
    params = (SCANS, [128, 256], ["tree", "hash", "fvdb"])
    param_names = ["model", "resolution", "implementation"]
    number = 1
    timeout = 180

    def setup(self, model, resolution, implementation):
        device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        data = DepthViews.from_scan(model, resolution, device)
        self.fusion = Reconstruction(data, implementation)
        _, _, _, vertices, faces = self.fusion.run()
        self.quality = scores(data.targets, data.render(vertices, faces))
        if self.quality["recall"] < 0.90 or self.quality["p95"] > 3.0:
            raise ValueError(f"held-out depth reconstruction failed for {model}: {self.quality}")

    def time_reconstruct(self, model, resolution, implementation):
        self.fusion.run()
        wp.synchronize_device(self.fusion.device)

    def track_silhouette_recall(self, model, resolution, implementation):
        return 100 * self.quality["recall"]

    def track_silhouette_precision(self, model, resolution, implementation):
        return 100 * self.quality["precision"]

    def track_median_depth_error(self, model, resolution, implementation):
        return self.quality["median"]

    def track_p95_depth_error(self, model, resolution, implementation):
        return self.quality["p95"]

    track_silhouette_recall.unit = track_silhouette_precision.unit = "%"
    track_median_depth_error.unit = track_p95_depth_error.unit = "voxels"
