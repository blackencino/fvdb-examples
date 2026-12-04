# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Sample an affine image of a sphere and differentiate in world coordinates.

An index point u maps to x = A u + origin. The scalar field in world
coordinates is phi(A^-1 (x - origin)). Its gradient is A^-T grad(phi), so a
unit outward normal is the normalized world gradient wherever it is nonzero.
The zero set follows the transform. An index-space signed distance generally
ceases to measure Euclidean distance in world units after shear or anisotropic
scaling. For a uniform scale s, multiply the index distance by abs(s) to
obtain the Euclidean world distance.
"""

import argparse

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def sample_world(
    field: sv.ValueField,
    points: wp.array[wp.vec3d],
    origin: wp.vec3d,
    world_to_index: wp.mat44d,
    values: wp.array[float],
):
    i = wp.tid()
    # Center in double before applying the inverse linear part of the matrix.
    local = wp.transform_vector(world_to_index, points[i] - origin)
    values[i] = sv.sample_value(field, local)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=("tree", "hash"), default="tree")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    field = sv.level_set_sphere(6, layout=args.layout, device=args.device)
    frame = wp.mat44d(-1.0, 0.5, 0.0, 1.25, 0.0, 2.0, 0.0, -3.0, 0.0, 0.0, 0.75, 2.0, 0.0, 0.0, 0.0, 1.0)
    origin = wp.transform_point(frame, wp.vec3d(0.0))
    probes = [wp.vec3d(5.8, 0.4, 0.2), wp.vec3d(0.2, 6.1, -0.3), wp.vec3d(0.3, -0.2, -5.9)]
    world = wp.array([wp.transform_point(frame, p) for p in probes], wp.vec3d, device=args.device, requires_grad=True)
    values = wp.empty(len(world), float, device=args.device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(sample_world, len(world), [field, world, origin, wp.inverse(frame)], [values], device=args.device)
    # Each independent query owns one scalar output; a unit seed gives its world gradient.
    tape.backward(grads={values: wp.ones_like(values)})
    gradients = world.grad.numpy()
    lengths = np.linalg.norm(gradients, axis=1)
    print("  index field    world gradient norm    outward world normal")
    for value, gradient, length in zip(values.numpy(), gradients, lengths, strict=True):
        print(f"{value:13.6f} {length:22.6f}    {gradient / length}")


if __name__ == "__main__":
    main()
