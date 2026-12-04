# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import itertools
import unittest
from typing import Any

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _mapped(view: sv.IndexMap, indices: wp.array[Any], values: Any, points: wp.array[wp.vec3d], out: wp.array[float]):
    i = wp.tid()
    out[i] = sv.sample_indexed(view, indices, values, points[i])


@wp.kernel
def _direct(view: sv.IndexMap, values: wp.array[float], points: wp.array[wp.vec3d], out: wp.array[float]):
    i = wp.tid()
    out[i] = sv.sample_indexed(view, values, points[i])


def _oracle(points, by_voxel, background, tensor, seed):
    values, gradients = [], []
    dv = np.zeros_like(tensor)
    for p, weight in zip(points, seed, strict=True):
        if not np.all(np.isfinite(p)):
            values.append(tensor[background])
            gradients.append(np.zeros(3))
            dv[background] += weight
            continue
        base = np.floor(p).astype(np.int64)
        frac = p - base
        value, grad = 0.0, np.zeros(3)
        for corner in itertools.product(range(2), repeat=3):
            c = by_voxel.get(tuple(base + corner), background)
            w = np.where(corner, frac, 1 - frac)
            value += tensor[c] * np.prod(w)
            grad += tensor[c] * np.where(corner, 1.0, -1.0) * np.array([w[1] * w[2], w[0] * w[2], w[0] * w[1]])
            dv[c] += weight * np.prod(w)
        values.append(value)
        gradients.append(weight * grad)
    return values, gradients, dv


class TestIndexedTensor(unittest.TestCase):
    def test_arbitrary_tensor_coordinates_and_wide_edge_adjoints(self):
        lo, hi = -(2**31), 2**31 - 1
        sites = np.array([[lo, 0, 0], [lo + 1, 0, 0], [7, 0, 0], [8, 0, 0], [hi - 1, 0, 0], [hi, 0, 0]], np.int32)
        positions = np.array(
            [[x, 0.25, 0.5] for x in (lo - 0.25, lo + 0.25, 7.75, 8.25, hi - 0.75, hi + 0.5, hi + 1, float("nan"))]
        )
        seed = np.array([1, 2, -1, 3, 2, -4, 7, 3], np.float32)
        for dev in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = sv.build_from_voxels(wp.array(sites, wp.vec3i, device=dev), layout)
                ordered = sv.active_voxels(grid).numpy()
                row_ids = np.array([np.flatnonzero(sites[:, 0] == p[0])[0] % 4 for p in ordered], np.int32)
                view = sv.index_map(grid, 4, wp.array(row_ids, int, device=dev))
                for rank, dtype in enumerate((int, wp.vec2i, wp.vec3i, wp.vec4i), 1):
                    with self.subTest(device=dev, layout=layout, rank=rank):
                        shape = (7,) if rank == 1 else (2,) * (rank - 1) + (4,)
                        tensor = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) * 0.5 - 2.0
                        # Distinct remap rows can alias a scalar, including the background.
                        indices = np.array(np.unravel_index([2, 5, 3, 5, 2], shape)).T.astype(np.int32)
                        vox = {tuple(p): tuple(indices[i]) for p, i in zip(ordered, row_ids, strict=True)}
                        ev, eg, edv = _oracle(positions, vox, tuple(indices[4]), tensor, seed)
                        index = wp.array(indices.ravel() if rank == 1 else indices, dtype, device=dev)
                        data = wp.array(tensor, wp.float32, device=dev, requires_grad=True)
                        q = wp.array(positions, wp.vec3d, device=dev, requires_grad=True)
                        out = wp.empty(len(q), float, device=dev, requires_grad=True)
                        with wp.Tape() as tape:
                            wp.launch(_mapped, len(q), [view, index, data, q], [out], device=dev)
                        tape.backward(grads={out: wp.array(seed, float, device=dev)})
                        np.testing.assert_array_equal(out.numpy(), ev)
                        np.testing.assert_array_equal(q.grad.numpy(), eg)
                        np.testing.assert_array_equal(data.grad.numpy(), edv)
                direct = wp.array([1.0, 3.0, 5.0, 7.0, 9.0], float, device=dev, requires_grad=True)
                q = wp.array(positions, wp.vec3d, device=dev, requires_grad=True)
                out = wp.empty(len(q), float, device=dev, requires_grad=True)
                with wp.Tape() as tape:
                    wp.launch(_direct, len(q), [view, direct, q], [out], device=dev)
                tape.backward(grads={out: wp.array(seed, float, device=dev)})
                expected = _oracle(
                    positions,
                    {tuple(p): (i,) for p, i in zip(ordered, row_ids, strict=True)},
                    (4,),
                    direct.numpy(),
                    seed,
                )
                for a, b in zip((out.numpy(), q.grad.numpy(), direct.grad.numpy()), expected, strict=True):
                    np.testing.assert_array_equal(a, b)
