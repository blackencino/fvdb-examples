# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Estimate a translation from distance measurements on a carved solid."""

import argparse

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol.examples._loss import mean_squared_error
from warp_spvol.examples._scene import carved_solid


@wp.kernel
def _measure(field: sv.ValueField, points: wp.array[wp.vec3], shift: wp.array[wp.vec3], out: wp.array[float]):
    i = wp.tid()
    out[i] = sv.sample_value(field, points[i] - shift[0])


def register(device="cpu", layout="tree", steps=24):
    """Fit three translation components and return target, estimate and objective history."""
    field = carved_solid(device, layout)
    q = np.random.default_rng(71).uniform(-4.6, 4.6, size=(384, 3)).astype(np.float32)
    points = wp.array(q, wp.vec3, device=device)
    truth = np.array([0.55, -0.35, 0.65], np.float32)
    target = wp.empty(len(q), float, device=device)
    wp.launch(_measure, len(q), [field, points, wp.array([truth], wp.vec3, device=device)], [target], device=device)
    estimate = np.zeros(3, np.float32)
    history = []
    for _ in range(steps):
        parameter = wp.array([estimate], wp.vec3, device=device, requires_grad=True)
        prediction = wp.empty_like(target, requires_grad=True)
        loss = wp.zeros(1, float, device=device, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(_measure, len(q), [field, points, parameter], [prediction], device=device)
            wp.launch(mean_squared_error, len(q), [prediction, target], [loss], device=device)
        tape.backward(loss=loss)
        history.append(float(loss.numpy()[0]))
        estimate -= parameter.grad.numpy()[0]
    return truth, estimate, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--layout", choices=("tree", "hash"), default="tree")
    options = parser.parse_args()
    truth, estimate, losses = register(options.device, options.layout)
    print(f"target {truth}, estimated {estimate}, mean squared error {losses[0]:.5g} -> {losses[-1]:.5g}")
