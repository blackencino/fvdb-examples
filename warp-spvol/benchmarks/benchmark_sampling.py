# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Resident queries using identical positions, interpolation, exterior and spatial field."""

import itertools

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _sample(view: sv.IndexMap, values: wp.array[float], q: wp.array[wp.vec3], out: wp.array[float]):
    i = wp.tid()
    out[i] = sv.sample_indexed(view, values, q[i])


@wp.kernel(module="unique")
def _native(volume: wp.uint64, values: wp.array[float], q: wp.array[wp.vec3], out: wp.array[float]):
    i = wp.tid()
    out[i] = wp.volume_sample_index(volume, q[i], wp.Volume.LINEAR, values, values[values.shape[0] - 1])


def _features(points):
    return np.asarray(1.0 + points @ np.array([0.25, -0.5, 0.125]), np.float32)


def _oracle(points, values, queries):
    # Dense row IDs are only an oracle. The measured grids both use the same sparse occupancy.
    background = len(points)
    rows = np.full((34, 34, 34), background, dtype=np.int32)
    rows[tuple((points + 17).T)] = np.arange(background)
    base = np.floor(queries).astype(np.int32)
    fraction = queries.astype(np.float64) - base
    samples = np.zeros(len(queries))
    spatial = np.zeros_like(fraction)
    adjoints = np.zeros(len(values))
    for corner in itertools.product((0, 1), repeat=3):
        ijk = np.clip(base + corner + 17, 0, 33)
        row = rows[tuple(ijk.T)]
        factors = np.where(corner, fraction, 1 - fraction)
        weight = factors.prod(axis=1)
        samples += weight * values[row]
        adjoints += np.bincount(row, weight, minlength=len(values))
        for dim in range(3):
            sign = 2 * corner[dim] - 1
            spatial[:, dim] += sign * values[row] * factors[:, (dim + 1) % 3] * factors[:, (dim + 2) % 3]
    return samples, adjoints, spatial


class ResidentSampling:
    """Time one synchronized resident lookup or one forward/reverse pair with identical gradient resets."""

    params = (["tree", "hash", "nanovdb-index"], ["cpu", "cuda:0"])
    param_names = ["layout", "device"]

    def setup(self, layout, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        if layout == "nanovdb-index" and (device == "cpu" or not hasattr(wp, "Volume")):
            raise NotImplementedError("the NanoVDB control requires stock Warp CUDA volume support")
        leaves = np.indices((4, 4, 4), dtype=np.int32).reshape(3, -1).T - 2
        leaves = leaves[np.sum(leaves, axis=1) % 4 != 0]
        slots = np.indices((8, 8, 8), dtype=np.int32).reshape(3, -1).T
        points = (leaves[:, None] * 8 + slots[None]).reshape(-1, 3)
        q = np.random.default_rng(536).uniform(-20, 20, (32768, 3)).astype(np.float32)
        self.queries = wp.array(q, wp.vec3, device=device, requires_grad=True)
        self.output = wp.empty(len(q), float, device=device, requires_grad=True)
        self.seed = wp.ones(len(q), float, device=device)
        if layout == "nanovdb-index":
            self.volume = wp.Volume.allocate_by_voxels(wp.array(points, wp.vec3i, device=device), 1.0, device=device)
            points = self.volume.get_voxels().numpy()
            self.kernel, descriptor = _native, self.volume.id
        else:
            self.grid = sv.build_blocks(wp.array(leaves, wp.vec3i, device=device), layout)
            self.kernel, descriptor = _sample, sv.index_map(self.grid, self.grid.active_count)
        payload = np.append(_features(points), np.float32(-1.25))
        self.values = wp.array(payload, device=device, requires_grad=True)
        self.args = [descriptor, self.values, self.queries]
        self.time_forward_backward(layout, device)
        value, dv, dq = _oracle(points, payload, q)
        np.testing.assert_allclose(self.output.numpy(), value, rtol=1e-5, atol=2e-6)
        grad = self.values.grad.numpy()
        np.testing.assert_allclose(grad[:-1], dv[:-1], rtol=2e-5, atol=2e-6)
        # The shared exterior row sums more than 20,000 contributions in float32.
        np.testing.assert_allclose(grad[-1], dv[-1], rtol=8e-5)
        np.testing.assert_allclose(self.queries.grad.numpy(), dq, rtol=1e-5, atol=4e-6)

    def time_trilinear(self, layout, device):
        wp.launch(self.kernel, len(self.output), self.args, [self.output], device=device)
        wp.synchronize_device(device)

    def time_forward_backward(self, layout, device):
        self.queries.grad.zero_()
        self.values.grad.zero_()
        with wp.Tape() as tape:
            wp.launch(self.kernel, len(self.output), self.args, [self.output], device=device)
        tape.backward(grads={self.output: self.seed})
        wp.synchronize_device(device)


class Traversal:
    params = (["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ["layout", "device"]

    def setup(self, layout, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        leaves = np.array([(i, 0, j) for i in range(-6, 7, 3) for j in range(4)], np.int32)
        self.grid = sv.build_blocks(wp.array(leaves, wp.vec3i, device=device), layout)
        rays = np.random.default_rng(71).uniform([0, 0, 0], [0, 12, 40], (512, 3)).astype(np.float32)
        rays[:, 0] = -60
        self.origins = wp.array(rays, wp.vec3, device=device)
        self.directions = wp.full(len(rays), wp.vec3(1, 0, 0), wp.vec3, device=device)
        self.view = sv.index_map(self.grid, self.grid.active_count)
        self.density = wp.full(self.grid.active_count + 1, 0.01, float, device=device)
        self.paths = self._trace()
        self.time_transmission(layout, device)

    def _trace(self):
        return sv.trace_rays(self.grid, self.origins, self.directions, (-60, 0, 0), (60, 12, 40))

    def time_build_paths(self, layout, device):
        self._trace()
        wp.synchronize_device(device)

    def time_transmission(self, layout, device):
        sv.transmission(self.paths, self.view, self.density)
        wp.synchronize_device(device)
