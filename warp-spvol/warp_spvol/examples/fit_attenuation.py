# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Estimate an extinction coefficient and an interior ramp width from two transmission images."""

import argparse

import numpy as np
import warp as wp
from warp.optim import Adam

import warp_spvol as sv
from warp_spvol.examples._loss import mean_squared_error as _loss
from warp_spvol.examples._scene import carved_solid


@wp.kernel
def _material(phi: wp.array[float], log_parameters: wp.array[float], extinction: wp.array[float]):
    i = wp.tid()
    if i == phi.shape[0]:
        extinction[i] = 0.0
    else:
        extinction[i] = wp.exp(log_parameters[0]) * sv.fog_density(phi[i], wp.exp(log_parameters[1]))


@wp.kernel(enable_backward=False)
def _signed_samples(field: sv.ValueField, xyz: wp.array[wp.vec3i], phi: wp.array[float]):
    i = wp.tid()
    phi[i] = sv.read_value(field, xyz[i])


def _rays(grid, width):
    lo = np.asarray(tuple(grid.directory.leaf_min)) * 8
    hi = (np.asarray(tuple(grid.directory.leaf_max)) + 1) * 8
    center = 0.5 * (lo + hi)
    diameter = np.linalg.norm(hi - lo)
    axis = (np.arange(width) + 0.5) / width - 0.5
    x, y = np.meshgrid(axis, axis)
    origins, directions = [], []
    for direction in ([0, 0, 1], [1, 0.5, 0.6]):
        forward = np.array(direction) / np.linalg.norm(direction)
        right = np.cross([0, 1, 0], forward)
        right /= np.linalg.norm(right)
        up = np.cross(forward, right)
        screen = center + diameter * (0.65 * x[..., None] * right + 0.65 * y[..., None] * up)
        origins.append((screen - diameter * forward).reshape(-1, 3))
        directions.append(np.tile(forward, (x.size, 1)))
    device = grid.leaf_coords.device
    return sv.trace_rays(
        grid,
        wp.array(np.concatenate(origins), wp.vec3d, device=device),
        wp.array(np.concatenate(directions), wp.vec3d, device=device),
        lo,
        hi,
    )


def prepare(field, width=32):
    """Trace two orthographic views once and retain one signed distance per occupied voxel."""
    if width < 1:
        raise ValueError("the image width must be positive")
    fog = sv.level_set_to_fog(field)
    if not fog.grid.active_count:
        raise ValueError("the example needs an occupied interior")
    xyz = sv.active_voxels(fog.grid)
    phi = wp.empty(len(xyz), float, device=xyz.device)
    wp.launch(_signed_samples, len(xyz), [field, xyz], [phi], device=xyz.device, record_tape=False)
    return phi, sv.index_map(fog.grid, len(xyz)), _rays(fog.grid, width)


def project(scene, parameters):
    """Render two views with material parameters expressed as log extinction and log ramp width."""
    phi, view, rays = scene
    if (
        not isinstance(parameters, wp.array)
        or parameters.shape != (2,)
        or parameters.dtype != wp.float32
        or parameters.device != phi.device
    ):
        raise ValueError("expected two float32 log parameters on the field device")
    density = wp.empty(len(phi) + 1, float, device=phi.device, requires_grad=parameters.requires_grad)
    wp.launch(_material, len(density), inputs=[phi, parameters], outputs=[density], device=phi.device)
    return sv.transmission(rays, view, density)


def recover(field, width=32, steps=640, truth=(0.45, 2.25), initial=(0.18, 1.15)):
    """Fit the extinction coefficient and ramp width on fixed geometry and ray paths.

    Distinguishing the two parameters requires observations through material
    both within and beyond the density ramp. If every sampled interior distance
    falls within the ramp, the images determine only extinction divided by width.
    """
    if steps < 1 or any(len(p) != 2 or not np.all(np.isfinite(p)) or min(p) <= 0 for p in (initial, truth)):
        raise ValueError("supply two positive material parameters and a positive iteration count")
    scene = prepare(field, width)
    device = field.values.device
    target = project(scene, wp.array(np.log(truth), float, device=device))
    param = wp.array(np.log(initial), float, device=device, requires_grad=True)
    optimizer = Adam([param], lr=0.055)
    loss = wp.zeros(1, float, device=device, requires_grad=True)
    losses = []
    for _ in range(steps):
        loss.zero_()
        with wp.Tape() as tape:
            image = project(scene, param)
            wp.launch(_loss, len(image), [image, target], [loss], device=device)
        tape.backward(loss=loss)
        losses.append(float(loss.numpy()[0]))
        optimizer.step([param.grad])
        tape.zero()
    recovered = project(scene, param)
    return (
        np.exp(param.numpy()),
        losses,
        target.numpy().reshape(2, width, width),
        recovered.numpy().reshape(2, width, width),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--layout", choices=("tree", "hash"), default="tree")
    parser.add_argument("--width", type=int, default=32)
    args = parser.parse_args()
    field = carved_solid(args.device, args.layout)
    estimated, losses, _, _ = recover(field, args.width)
    print(f"Extinction {estimated[0]:.5f} per voxel, ramp width {estimated[1]:.5f} voxels")
    print(f"Transmission-image mean squared error {losses[0]:.5g} to {losses[-1]:.5g}")


if __name__ == "__main__":
    main()
