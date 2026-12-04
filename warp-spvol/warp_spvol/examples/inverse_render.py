# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Fit an orthographic camera's planar translation and yaw from a sparse-field depth image."""

import argparse
from pathlib import Path

import numpy as np
import warp as wp
from warp.optim import Adam

import warp_spvol as sv
from warp_spvol.examples._scene import carved_solid as scene


@wp.kernel
def _camera(pixels: wp.array[wp.vec2], pose: wp.array[wp.vec3], rays: wp.array[wp.vec2]):
    i = wp.tid()
    x = pixels[i]
    t = pose[0]
    c, s = wp.cos(t[2]), wp.sin(t[2])
    rays[i] = wp.vec2(c * x[0] - s * x[1] + t[0], s * x[0] + c * x[1] + t[1])


@wp.kernel
def _loss(
    depth: wp.array[float],
    target: wp.array[float],
    hits: wp.array[int],
    target_hits: wp.array[int],
    result: wp.array[float],
):
    i = wp.tid()
    if hits[i] >= 0 and target_hits[i] >= 0:
        error = depth[i] - target[i]
        wp.atomic_add(result, 0, error * error / float(depth.shape[0]))
    elif (hits[i] >= 0) != (target_hits[i] >= 0):
        # A silhouette mismatch contributes to the metric. Its visibility decision is discrete.
        wp.atomic_add(result, 0, 4.0 / float(depth.shape[0]))


def render(field, pixels, pose):
    rays = wp.empty_like(pixels, requires_grad=pose.requires_grad)
    wp.launch(_camera, len(pixels), [pixels, pose], [rays], device=pixels.device)
    return sv.surface_height(field, rays, -7, 7)


def recover(device="cpu", layout="tree", width=32, steps=70):
    """Return target and recovered camera poses, error history, and the depth-image pair."""
    field = scene(device, layout)
    axis = np.linspace(-4.9, 5.1, width, dtype=np.float32)
    xy = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    pixels = wp.array(xy, wp.vec2, device=device)
    truth = np.array([0.42, -0.29, 0.19], np.float32)
    target, target_hits = render(field, pixels, wp.array([truth], wp.vec3, device=device))
    pose = wp.zeros(1, wp.vec3, device=device, requires_grad=True)
    optimizer = Adam([pose], lr=0.035)
    loss = wp.zeros(1, float, device=device, requires_grad=True)
    losses = []
    for _ in range(steps):
        loss.zero_()
        with wp.Tape() as tape:
            image, hits = render(field, pixels, pose)
            wp.launch(_loss, len(pixels), [image, target, hits, target_hits], [loss], device=device)
        tape.backward(loss=loss)
        optimizer.step([pose.grad])
        losses.append(float(loss.numpy()[0]))
        tape.zero()
    image, _ = render(field, pixels, pose)
    return truth, pose.numpy()[0], losses, target.numpy().reshape(width, width), image.numpy().reshape(width, width)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=("tree", "hash"), default="tree")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--image", type=Path, help="write target and recovered depth images side by side as a PGM")
    args = parser.parse_args()
    target, estimate, error, a, b = recover(args.device, args.layout)
    print(f"Target (x,y,yaw) {target}, estimated {estimate}, depth loss {error[0]:.5g} -> {error[-1]:.5g}")
    if args.image:
        pair = np.concatenate([a, b], axis=1)
        grey = np.rint(255 * (pair - pair.min()) / max(np.ptp(pair), 1e-6)).astype(np.uint8)
        with args.image.open("wb") as image:
            image.write(f"P5\n{grey.shape[1]} {grey.shape[0]}\n255\n".encode("ascii"))
            image.write(grey.tobytes())


if __name__ == "__main__":
    main()
