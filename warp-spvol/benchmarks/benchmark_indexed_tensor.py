# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _sample(
    view: sv.IndexMap,
    coordinates: wp.array[wp.vec4i],
    tensor: wp.array4d[float],
    points: wp.array[wp.vec3],
    output: wp.array[float],
):
    i = wp.tid()
    output[i] = sv.sample_indexed(view, coordinates, tensor, points[i])


def _rows(p):
    return (p[:, 0] + 7 * p[:, 1] + 19 * p[:, 2]) % 127


class IndexedTensorSampling:
    params = (["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ("layout", "device")

    def setup(self, layout, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        rng = np.random.default_rng(932)
        sites = np.indices((32, 24, 16)).reshape((3, -1)).T.astype(np.int32) - 12
        sites = sites[(sites.sum(axis=1) % 7 != 0)]
        self.grid = sv.build_from_voxels(wp.array(sites, wp.vec3i, device=device), layout)
        xyz = sv.active_voxels(self.grid).numpy()
        self.mapping = sv.index_map(self.grid, 127, wp.array(_rows(xyz), int, device=device))
        shape = (3, 4, 5, 6)
        flat = rng.integers(0, np.prod(shape), 128)
        flat[[0, 4, -1]] = 3
        addresses = np.asarray(np.unravel_index(flat, shape)).T.astype(np.int32)
        self.indices = wp.array(addresses, wp.vec4i, device=device)
        self.table = rng.uniform(-1, 1, shape).astype(np.float32)
        self.tensor = wp.array(self.table, float, device=device, requires_grad=True)
        self.positions = (rng.integers(-17, 25, (32768, 3)) + rng.integers(1, 8, (32768, 3)) / 8).astype(np.float32)
        self.points = wp.array(self.positions, wp.vec3, device=device, requires_grad=True)
        self.out = wp.empty(len(self.points), float, device=device, requires_grad=True)
        self.seed = wp.full(len(self.points), value=1 / 256, dtype=float, device=device)
        self.time_interpolate(layout, device)
        # A dense array of external scalar offsets provides an independent seam/background reference.
        dense = np.full((32, 24, 16), flat[-1])
        dense[tuple((sites + 12).T)] = flat[_rows(sites)]
        base = np.floor(self.positions).astype(np.int32)
        frac = self.positions - base
        expected = np.zeros(len(base))
        for c in np.ndindex(2, 2, 2):
            q = base + c + 12
            inside = np.all((q >= 0) & (q < dense.shape), axis=1)
            index = np.full(len(q), flat[-1])
            index[inside] = dense[tuple(q[inside].T)]
            weight = np.prod(np.where(c, frac, 1 - frac), axis=1)
            expected += self.table.flat[index] * weight
        np.testing.assert_allclose(self.out.numpy(), expected, atol=3e-7, rtol=0)
        with wp.Tape() as self.tape:
            wp.launch(
                _sample,
                len(self.points),
                [self.mapping, self.indices, self.tensor, self.points],
                [self.out],
                device=device,
            )
        self.time_backward(layout, device)

    def time_interpolate(self, layout, device):
        wp.launch(
            _sample, len(self.points), [self.mapping, self.indices, self.tensor, self.points], [self.out], device=device
        )
        wp.synchronize_device(device)

    def time_backward(self, layout, device):
        self.tape.zero()
        self.tape.backward(grads={self.out: self.seed})
        wp.synchronize_device(device)
