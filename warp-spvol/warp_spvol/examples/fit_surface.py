# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Fit a sphere to an observed enclosed volume through its extracted triangle mesh."""

import argparse
import math
from pathlib import Path

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol.examples._mesh_io import write_obj


@wp.kernel
def _sphere(grid: sv.Grid, radius: wp.array[float], samples: wp.array[float]):
    i = wp.tid()
    p = wp.vec3(sv.slot_coord(grid.leaf_coords[i >> 9], i))
    samples[i] = wp.length(p - wp.vec3(0.147, 0.312, -0.219)) - radius[0]


@wp.kernel
def _volume(vertices: wp.array[wp.vec3], faces: wp.array[wp.vec3i], volume: wp.array[wp.float64]):
    f = faces[wp.tid()]
    a, b, c = wp.vec3d(vertices[f[0]]), wp.vec3d(vertices[f[1]]), wp.vec3d(vertices[f[2]])
    wp.atomic_add(volume, 0, wp.dot(a, wp.cross(b - a, c - a)) / wp.float64(6.0))


def fit(device="cpu", layout="tree", target_volume=900.0):
    """Return (iteration history, vertices, faces) for a target volume in cubic voxels."""
    if not math.isfinite(target_volume) or not 100 <= target_volume <= 3000:
        raise ValueError("choose a volume between 100 and 3000 cubic voxels for this example's domain")
    leaves = np.indices((4, 4, 4), dtype=np.int32).reshape(3, -1).T - 2
    grid = sv.build_blocks(wp.array(leaves, wp.vec3i, device=device), layout)
    radius = 5.15
    history = []
    for _ in range(12):
        parameter = wp.array([radius], float, device=device, requires_grad=True)
        samples = wp.empty(grid.active_count, float, device=device, requires_grad=True)
        total = wp.zeros(1, wp.float64, device=device, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(_sphere, len(samples), [grid, parameter], [samples], device=device)
            vertices, faces, _ = sv.marching_cubes(grid, samples)
            wp.launch(_volume, len(faces), [vertices, faces], [total], device=device)
        tape.backward(loss=total)
        volume = float(total.numpy()[0])
        derivative = math.copysign(1, volume) * float(parameter.grad.numpy()[0])
        residual = abs(volume) - target_volume
        history.append((radius, abs(volume), derivative))
        if abs(residual) <= 1e-6 * target_volume:
            return history, vertices, faces
        if not math.isfinite(derivative) or derivative <= 0:
            raise RuntimeError("surface extraction produced a singular volume gradient")
        radius -= max(-2.0, min(2.0, residual / derivative))
    raise RuntimeError("volume fit failed to converge")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume", type=float, default=900.0, help="observed volume in cubic voxels")
    parser.add_argument("--layout", choices=("tree", "hash"), default="tree")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--obj", type=Path, help="write the recovered surface in Wavefront OBJ format")
    args = parser.parse_args()
    history, vertices, faces = fit(args.device, args.layout, args.volume)
    print("    radius       volume      dV/dr")
    for radius, volume, derivative in history:
        print(f"{radius:10.5f} {volume:12.5f} {derivative:10.4f}")
    if args.obj:
        write_obj(args.obj, vertices.numpy(), faces.numpy())


if __name__ == "__main__":
    main()
