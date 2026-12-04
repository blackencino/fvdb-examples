# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Voxelize a triangle mesh, edit its field, and export the recovered isosurface."""

import argparse
import importlib
from pathlib import Path

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol.examples._mesh_io import write_obj


@wp.kernel(enable_backward=False)
def _unsigned_samples(grid: sv.Grid, field: sv.DistanceIndexGrid, out: wp.array[float]):
    i = wp.tid()
    p = sv.slot_coord(grid.leaf_coords[i >> 9], i)
    out[i] = sv.read_distance(field, p) - 1.0


def load_mesh(path):
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return data["vertices"], data["faces"]
    try:
        trimesh = importlib.import_module("trimesh")
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "install warp-spvol[mesh-io] for PLY or OBJ input, or provide a vertices/faces NPZ"
        ) from error
    mesh = trimesh.load_mesh(path, process=False)
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def process(vertices, faces, *, device="cpu", layout="tree", resolution=64, unsigned=False, flow_steps=0):
    """Return edited vertices in the input coordinate system and a zero-based triangle array.

    The largest source dimension spans resolution voxels. Signed extraction assumes a
    closed mesh. Unsigned extraction produces a one-voxel offset surface around the
    input, including both sides and the boundary of an open mesh.
    """
    vertices = np.asarray(vertices)
    faces = np.asarray(faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("expected finite vertices of shape (N, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu" or not len(faces):
        raise ValueError("expected nonempty integer triangle indices of shape (M, 3)")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("triangle index outside vertex array")
    if resolution < 8 or flow_steps < 0:
        raise ValueError("resolution must be at least eight and flow_steps nonnegative")
    v = vertices.astype(np.float64)
    extent = np.ptp(v, axis=0).max()
    if extent <= 0:
        raise ValueError("mesh must have a positive extent")
    center = (v.min(0) + v.max(0)) * 0.5
    scale = resolution / extent
    points = wp.array(np.asarray((v - center) * scale, np.float32), wp.vec3, device=device)
    indices = wp.array(faces, wp.vec3i, device=device)
    if unsigned:
        udf = sv.mesh_to_udf(points, indices, 3, layout=layout)
        grid = sv.build_blocks(udf.leaf_coords, layout)
        phi = wp.empty(grid.active_count, float, device=device)
        wp.launch(_unsigned_samples, len(phi), [grid, udf], [phi], device=device)
        # Shift the distance before editing so the offset surface has negative interior.
        field = sv.value_field(grid, phi, 2)
    else:
        field = sv.mesh_to_sdf(points, indices, 3, layout=layout)
    if flow_steps:
        field = sv.mean_curvature_flow(field, 0.1, steps=flow_steps, half_width=2)
    verts, triangles, _ = sv.marching_cubes(field.grid, field.values)
    return verts.numpy() / scale + center, triangles.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="output OBJ")
    parser.add_argument("--resolution", type=int, default=64)
    parser.add_argument("--unsigned", action="store_true", help="extract an offset surface for an open triangle mesh")
    parser.add_argument("--flow-steps", type=int, default=0)
    parser.add_argument("--layout", choices=("tree", "hash"), default="tree")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    v, f = process(
        *load_mesh(args.input),
        device=args.device,
        layout=args.layout,
        resolution=args.resolution,
        unsigned=args.unsigned,
        flow_steps=args.flow_steps,
    )
    write_obj(args.output, v, f)
    print(f"Wrote {len(v)} vertices and {len(f)} triangles to {args.output}")


if __name__ == "__main__":
    main()
