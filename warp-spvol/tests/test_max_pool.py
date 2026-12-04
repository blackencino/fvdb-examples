# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


def _grid(points, layout, device):
    return sv.build_from_voxels(wp.array(points, dtype=wp.vec3i, device=device), layout)


class TestMaxPooling(unittest.TestCase):
    def test_winners_and_adjoint(self):
        points = [[-9, 0, 0], [-8, 0, 0], [0, 0, 0], [1, 0, 0], [7, 7, 7], [8, 0, 0], [65, 1, 0]]
        rows_at = dict(zip(map(tuple, points), [1, 2, 3, 4, 5, 1, 2], strict=True))
        base = np.array([[-4, 18, 6], [-1, 0, -3], [2, 7, 0], [2, -3, 5], [2, 7, 4], [0, 7, 0]], np.float32)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                fine = _grid(points[::-1], layout, device)
                rows = [rows_at[tuple(p)] for p in sv.active_voxels(fine).numpy()]
                view = sv.index_map(fine, 2, wp.array(rows, dtype=int, device=device))
                for bits in (0, 1, 4, 30):
                    factor = 1 << bits
                    blocks = set(map(tuple, np.array(points) // factor))
                    blocks.discard(tuple(np.array(points[-1]) // factor))
                    blocks.add((20000, 1, 0))
                    coarse = _grid(sorted(blocks), layout, device)
                    parents = list(map(tuple, sv.active_voxels(coarse).numpy()))
                    for dtype, width in ((wp.float32, 1), (wp.vec3, 3), (wp.float32, 3)):
                        with self.subTest(device=device, layout=layout, factor=factor, dtype=dtype, width=width):
                            data = base[:, :width].copy()
                            values = wp.array(
                                data[:, 0] if width == 1 else data, dtype, device=device, requires_grad=True
                            )
                            with wp.Tape() as tape:
                                y = sv.pool_features(view, values, coarse, factor, reduction="max")
                            seed = np.arange(1, y.size * (width if dtype == wp.vec3 else 1) + 1, dtype=np.float32)
                            seed = seed.reshape(-1, width)
                            tape.backward(grads={y: wp.array(seed[:, 0] if width == 1 else seed, dtype, device=device)})
                            expected = np.full((len(parents), width), -np.inf, np.float32)
                            gradient = np.zeros_like(data)
                            for i, parent in enumerate(parents):
                                group = [
                                    rows_at[p] for p in sorted(rows_at) if tuple(np.asarray(p) // factor) == parent
                                ]
                                if group:
                                    for c in range(width):
                                        winner = group[int(np.argmax(data[group, c]))]
                                        expected[i, c] = data[winner, c]
                                        gradient[winner, c] += seed[i, c]
                            np.testing.assert_array_equal(y.numpy().reshape(-1, width), expected)
                            np.testing.assert_array_equal(values.grad.numpy().reshape(-1, width), gradient)

    def test_empty_strided_and_nonfinite_values(self):
        for device in wp.get_devices():
            fine = _grid([[0, 0, 0], [1, 0, 0]], "hash", device)
            coarse = _grid([[0, 0, 0], [8, 0, 0]], "hash", device)
            parent = list(map(tuple, sv.active_voxels(coarse).numpy())).index((0, 0, 0))
            xyz = sv.active_voxels(fine).numpy()
            view = sv.index_map(fine, 0)
            src = np.array([[np.nan, 0, -np.inf, 0, np.inf, 0], [-3.0, 0, -np.inf, 0, np.inf, 0]], np.float32)
            full = wp.array(src[xyz[:, 0]], device=device, requires_grad=True)
            values = full[:, ::2]
            with wp.Tape() as tape:
                out = sv.pool_features(view, values, coarse, reduction="max")
            tape.backward(grads={out: wp.ones_like(out)})
            np.testing.assert_array_equal(out.numpy()[parent], [-3.0, -np.inf, np.inf])
            np.testing.assert_array_equal(out.numpy()[1 - parent], [-np.inf] * 3)
            np.testing.assert_array_equal(
                full.grad.numpy(), np.array([[0, 0, 0, 0, 1, 0], [1, 0, 0, 0, 0, 0]])[xyz[:, 0]]
            )
            empty = _grid([], "tree", device)
            self.assertEqual(sv.pool_features(view, values, empty, reduction="max").shape, (0, 3))
            empty_map = sv.index_map(empty, 0)
            np.testing.assert_array_equal(sv.pool_features(empty_map, values, coarse, reduction="max").numpy(), -np.inf)
            with self.assertRaisesRegex(ValueError, "reduction"):
                sv.pool_features(view, values, coarse, reduction="minimum")
