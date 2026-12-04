# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Redistance and smooth a narrow-band scalar field on fixed voxel support."""

import argparse

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol import laplacian_smooth, redistance, subcell_redistance, taubin_smooth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--layout", choices=("tree", "hash"), default="tree")
    method = parser.add_mutually_exclusive_group()
    method.add_argument(
        "--redistance", action="store_true", help="run the complete redistancing and smoothing procedure"
    )
    method.add_argument("--subcell", action="store_true", help="compose anchored redistancing and Taubin smoothing")
    args = parser.parse_args()
    sphere = sv.level_set_sphere(24, half_width=4, layout=args.layout, device=args.device)
    view, rows = sv.value_to_index(sphere, value_range=(-4, 4), background=4)
    points = sv.active_voxels(view.grid).numpy()
    exact = rows.numpy()[:-1]
    checker = np.where(points.sum(axis=1) % 2, 0.4, -0.4).astype(np.float32)
    noisy = wp.array(exact + checker, float, device=args.device)
    if args.subcell:
        anchored = subcell_redistance(view.grid, noisy, band=4)
        filtered = laplacian_smooth(view.grid, anchored, taubin=True, boundary_value=4)
        result = subcell_redistance(view.grid, filtered, band=4).numpy()
    elif args.redistance:
        result = redistance(view.grid, noisy, 4, iterations=12, smooth=1).numpy()
    else:
        result = taubin_smooth(view.grid, noisy, 4).numpy()
    surface = np.abs(exact) < 1
    rmse = np.sqrt(np.mean((result[surface] - exact[surface]) ** 2))
    print(f"{surface.sum()} near-surface samples: RMS noise fell from 0.400 to {rmse:.4f} voxel")


if __name__ == "__main__":
    main()
