# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Calibrate a signed field's isovalue from measured surface depths."""

import argparse

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol.examples._loss import mean_squared_error


def fit(device="cpu", layout="tree"):
    """Fit the boundary of a radius-24.65 sphere using a radius-24 sampled SDF."""
    radius, offset = 24.0, 0.65
    field = sv.level_set_sphere(radius, layout=layout, device=device)
    xy = np.indices((29, 29)).reshape(2, -1).T - 14
    r2 = np.sum(xy * xy, axis=1)
    # Keep a central detector disk so each ray has a transverse hit throughout the fit.
    xy, r2 = xy[r2 <= 14**2], r2[r2 <= 14**2]
    source = -32.0
    origins = wp.array(np.column_stack((xy, np.full(len(xy), source))), wp.vec3d, device=device)
    directions = wp.full(len(xy), wp.vec3d(0, 0, 1), device=device)
    # An analytic sphere supplies observations independently of the sampled field.
    observed = wp.array(-np.sqrt((radius + offset) ** 2 - r2) - source, wp.float64, device=device)
    bounds = ((-32,) * 3, (32,) * 3)
    estimate = 0.0
    history = []
    for _ in range(16):
        level = wp.array([estimate], wp.float64, device=device, requires_grad=True)
        loss = wp.zeros(1, wp.float64, device=device, requires_grad=True)
        with wp.Tape() as tape:
            depth = sv.intersect_isosurface(field, origins, directions, *bounds, level=level)
            wp.launch(mean_squared_error, len(depth), [depth, observed], [loss], device=device)
        tape.backward(loss=loss)
        history.append((estimate, float(loss.numpy()[0])))
        estimate -= 0.35 * float(level.grad.numpy()[0])
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--layout", choices=("tree", "hash"), default="tree")
    args = parser.parse_args()
    history = fit(args.device, args.layout)
    level, loss = history[-1]
    print(f"Analytic offset 0.65 voxel, fitted trilinear level {level:.6f}")
    print(f"Depth RMSE {np.sqrt(history[0][1]):.6g} -> {np.sqrt(loss):.6g} voxels")


if __name__ == "__main__":
    main()
