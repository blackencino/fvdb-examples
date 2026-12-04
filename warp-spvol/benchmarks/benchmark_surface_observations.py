# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time sparse field-to-surface supervision, including extraction and point assignments."""

import os

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol.examples.surface_observations import surface_observation_loss


class SurfaceObservations:
    params = ["tree", "hash"]
    param_names = ["layout"]

    def setup(self, layout):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        field = sv.level_set_sphere(23.8, layout=layout, device=self.device)
        self.grid = field.grid
        self.values = wp.clone(field.values, requires_grad=True)
        rng = np.random.default_rng(380)
        directions = rng.normal(size=(2048, 3))
        observations = directions * (24.0 / np.linalg.norm(directions, axis=1, keepdims=True))
        self.points = wp.array(observations, wp.vec3, device=self.device)
        self.seeds = wp.full(len(observations), 1.0 / len(observations), dtype=wp.float64, device=self.device)
        self.time_loss_and_backward(layout)

    def time_loss(self, layout):
        surface_observation_loss(self.grid, self.values, self.points)
        wp.synchronize_device(self.device)

    def time_loss_and_backward(self, layout):
        self.values.grad.zero_()
        with wp.Tape() as tape:
            loss = surface_observation_loss(self.grid, self.values, self.points)
        tape.backward(grads={loss: self.seeds})
        wp.synchronize_device(self.device)
