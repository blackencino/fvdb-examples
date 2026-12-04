# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Fit material, contact or deformation parameters to independent observations."""

import argparse

import numpy as np
import warp as wp

import warp_spvol as sv


def _box_length(origin, direction, lower, upper):
    """Independent double-precision ray/box oracle for the piecewise-constant phantom."""
    enter, leave = 0.0, np.inf
    for x, v, a, b in zip(origin, direction, lower, upper, strict=True):
        if v == 0:
            if not a <= x < b:
                return 0.0
        else:
            ends = ((a - x) / v, (b - x) / v)
            enter = max(enter, min(ends))
            leave = min(leave, max(ends))
    return max(0.0, leave - enter) * np.linalg.norm(direction)


def tomography(device="cpu", layout="tree"):
    """Make a four-material Beer-Lambert transmission fit, including a learnable ambient medium.

    Returns a simulation callable taking a Warp parameter array, true densities, an
    initial guess, and independent synthetic detector measurements. Each active voxel
    shares a feature row with the other voxels in its material. Empty voxels index
    the fourth row. Spatial paths are computed once and reused by every optimizer step.
    """
    boxes = [((1, 1, 1), (4, 4, 4)), ((4, 2, 3), (7, 5, 6)), ((1, 5, 2), (5, 7, 6))]
    material = np.full((8, 8, 8), -1, np.int32)
    for row, (lo, hi) in enumerate(boxes):
        material[tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))] = row
    material = material.ravel()
    mask = material >= 0
    grid = sv.build_grid(wp.zeros(1, wp.vec3i, device=device), wp.array(mask, device=device), layout)
    mapping = sv.index_map(grid, 3, wp.array(material[mask], device=device))
    origins = []
    directions = []
    for u, v in [(1.5, 1.5), (3.5, 3.5), (4.5, 4.5), (5.5, 3.5), (2.5, 5.5), (6.5, 6.5), (0.5, 0.5)]:
        origins.extend([(-2, u, v), (u, -2, v)])
        directions.extend([(1, 0, 0), (0.05, 1, -0.035)])
    origins = np.asarray(origins, np.float32)
    directions = np.asarray(directions, np.float32)
    paths = sv.trace_rays(
        grid,
        wp.array(origins, wp.vec3, device=device),
        wp.array(directions, wp.vec3, device=device),
        (0, 0, 0),
        (8, 8, 8),
    )
    design = []
    for o, d in zip(origins.astype(float), directions.astype(float), strict=True):
        lengths = [_box_length(o, d, lo, hi) for lo, hi in boxes]
        ambient = _box_length(o, d, (0, 0, 0), (8, 8, 8)) - sum(lengths)
        design.append([*lengths, ambient])
    truth = np.array([0.19, 0.31, 0.13, 0.035], np.float32)
    observed = np.exp(-np.array(design) @ truth)
    return lambda rho: sv.transmission(paths, mapping, rho), truth, np.full(4, 0.085, np.float32), observed


@wp.kernel
def _terrain(grid: sv.Grid, parameters: wp.array[float], phi: wp.array[float]):
    i = wp.tid()
    p = sv.slot_coord(grid.leaf_coords[i >> 9], i)
    phi[i] = float(p[2]) - parameters[0] - parameters[1] * (float(p[0]) - 3.0)


@wp.kernel
def _impact(launch: wp.array[wp.vec2], surface: wp.array[float], parameters: wp.array[float], result: wp.array[float]):
    i = wp.tid()
    distance = launch[i][0] - surface[i]
    speed = launch[i][1]
    gravity = parameters[2]
    result[i] = 2.0 * distance / (wp.sqrt(speed * speed + 2.0 * gravity * distance) + speed)


def contact(device="cpu", layout="tree"):
    """Make an inverse first-contact problem on terrain with unknown offset, slope and gravity.

    Observations use the continuous ballistic solution above an inclined plane.
    The simulation constructs the terrain field, differentiates its interpolated first
    crossing, then predicts each particle's fall time. Returns the same tuple as tomography.
    """
    grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device), layout)
    xy = np.array(
        [[1.2, 0.8], [5.4, 1.1], [2.1, 2.6], [6.1, 4.2], [0.8, 5.1], [4.7, 3.1], [3.3, 2.8], [2.8, 1.5]], np.float32
    )
    launches = np.array(
        [[5, 0.8], [7, 1.5], [12, 0.4], [5.5, 0.3], [8.5, 1.2], [11.9, 0.1], [14, 0.6], [6, 1.8]], np.float32
    )
    points = wp.array(xy, wp.vec2, device=device)
    initial = wp.array(launches, wp.vec2, device=device)
    truth = np.array([2.37, 0.26, 2.2], np.float32)
    height = truth[0] + truth[1] * (xy[:, 0].astype(float) - 3)
    distance = launches[:, 0] - height
    speed = launches[:, 1].astype(float)
    observed = 2 * distance / (np.sqrt(speed**2 + 2 * truth[2] * distance) + speed)

    def simulate(parameters):
        phi = wp.empty(grid.active_count, float, device=device, requires_grad=parameters.requires_grad)
        wp.launch(_terrain, len(phi), [grid, parameters], [phi], device=device)
        heights, _ = sv.surface_height(sv.value_field(grid, phi, 8), points, 0, 7)
        times = wp.empty(len(points), float, device=device, requires_grad=parameters.requires_grad)
        wp.launch(_impact, len(points), [initial, heights, parameters], [times], device=device)
        return times

    return simulate, truth, np.array([1.92, 0.11, 2.7], np.float32), observed


@wp.kernel
def _surface_residual(field: sv.ValueField, points: wp.array[wp.vec3d], shear: wp.array[float], out: wp.array[float]):
    i = wp.tid()
    p = points[i]
    u = p[1] / wp.float64(13.0)
    # Undo the z shear before evaluating the rear-dependent x shear.
    z = p[2] - wp.float64(shear[1]) * (wp.float64(1) - u * u)
    rear = wp.max(z / wp.float64(13.0), wp.float64(0))
    x = p[0] - wp.float64(shear[0]) * u - wp.float64(shear[2]) * rear * rear
    out[i] = sv.sample_value(field, wp.vec3d(x, p[1], z))


def shear(device="cpu", layout="tree", *, include_rear=True):
    """Recover two successive volume-preserving shears from unpaired surface samples.

    An x displacement depends on y and on the positive half of z. A second
    displacement in z depends on y. Their triangular Jacobians each have
    determinant one. Sampling the original field at the inverse map gives a
    signed residual at each observed point. The front observations stay
    outside the rear shear during the illustrated fit, so its unobserved
    coefficient stays at its initial value.
    """
    field = sv.level_set_sphere(13, half_width=5, device=device, layout=layout)
    # Permutations of (3, 4, 12) lie exactly on the radius-13 sphere.
    points = np.array(
        [
            (12, 4, -3),
            (-12, -3, -4),
            (4, -12, -3),
            (-3, 4, -12),
            (3, 12, -4),
            (-4, -3, -12),
            (12, -3, 4),
            (-3, -4, 12),
            (4, 3, 12),
            (-12, 4, 3),
        ],
        dtype=float,
    )
    if not include_rear:
        points = points[points[:, 2] < 0]
    truth = np.array([1.8, -1.3, 2.25], dtype=np.float32)
    u, rear = points[:, 1] / 13, np.maximum(points[:, 2] / 13, 0)
    points[:, 0] += truth[0] * u + truth[2] * rear**2
    points[:, 2] += truth[1] * (1 - u**2)
    observed = wp.array(points, wp.vec3d, device=device)

    def simulate(parameters):
        residual = wp.empty(len(observed), float, device=device, requires_grad=parameters.requires_grad)
        wp.launch(_surface_residual, len(observed), [field, observed, parameters], [residual], device=device)
        return residual

    return simulate, truth, np.array([0.23, -0.32, 0.42], np.float32), np.zeros(len(observed))


PROBLEMS = {"contact": contact, "tomography": tomography, "shear": shear}


def linearize(simulate, guess, device):
    """Evaluate measurements and their small dense Jacobian using reverse-mode Warp Tape."""
    parameters = wp.array(guess, dtype=float, device=device, requires_grad=True)
    with wp.Tape() as tape:
        observations = simulate(parameters)
    jacobian = []
    for seed in np.eye(len(observations), dtype=np.float32):
        tape.zero()
        tape.backward(grads={observations: wp.array(seed, device=device)})
        jacobian.append(parameters.grad.numpy().copy())
    return observations.numpy(), np.array(jacobian)


def fit(problem, device="cpu", layout="tree"):
    """Use Gauss-Newton on the small parameter vector. Return truth, estimate and residual history."""
    simulate, truth, guess, observed = problem(device, layout)
    history = []
    for _ in range(8):
        prediction, jacobian = linearize(simulate, guess, device)
        residual = prediction - observed
        history.append(np.sqrt(np.mean(residual**2)))
        if history[-1] < 2e-6:
            break
        step = np.linalg.lstsq(jacobian.astype(float), residual, rcond=None)[0]
        guess = np.asarray(guess - step, dtype=np.float32)
    return truth, guess, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem", choices=PROBLEMS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--layout", choices=("tree", "hash"), default="tree")
    args = parser.parse_args()
    target, estimate, error = fit(PROBLEMS[args.problem], args.device, args.layout)
    print(f"Target {target}, fit {estimate}, RMS residual {error[0]:.6g} -> {error[-1]:.6g}")
