# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import math
import unittest

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol.examples import tiled_material as mat
from warp_spvol.examples import tiled_radiograph as rad


@wp.kernel
def _transmission(path: rad.MaterialSegments, rho: wp.array[wp.float64], out: wp.array[wp.float64]):
    i = wp.tid()
    out[i] = wp.exp(-rad.material_optical_depth(path, i, rho) / wp.float64(4096))


class TestTiledRadiograph(unittest.TestCase):
    def test_coarse_cavities_leaf_overrides_and_material_adjoint(self):
        for dev in wp.get_devices():

            def array(x, dtype, device=dev):
                return wp.array(x, dtype, device=device)

            origin = array([[0, 0, 0]], wp.vec3i)
            layers = (
                (origin, array([[1, 1]], wp.vec2i)),
                (origin, array([[2, 0]], wp.vec2i)),
                (array([[8, 0, 0]], wp.vec3i), array([[2, 1]], wp.vec2i)),
            )
            flags = np.zeros(512, dtype=bool)
            flags[[0, 64]] = True
            rows = wp.full(512, 3, wp.int32, device=dev)
            for layout in ("tree", "hash"):
                with self.subTest(layout=layout, device=dev):
                    leaves = sv.build_grid(array([[2, 0, 0]], wp.vec3i), array(flags, bool), layout)
                    f = mat.tiled_material(layers, leaves, rows, 4)
                    index = rad.prepare_traversal(f)
                    # The first ray crosses one 128-wide cavity with an 8-wide active tile
                    # and two active voxels in the explicit leaf. The reverse sees the same material.
                    starts = array(
                        [
                            [-1, 0.5, 0.5],
                            [4097, 0.5, 0.5],
                            [-1, 8.5, 1.5],
                            [-1, -1, -1],
                            [8, 0, 0],
                            [4097, 0.5, 0.5],
                            [float("nan"), 0, 0],
                        ],
                        wp.vec3d,
                    )
                    ends = array(
                        [
                            [4097, 0.5, 0.5],
                            [-1, 0.5, 0.5],
                            [4097, 8.5, 1.5],
                            [129, 129, 129],
                            [8, 0, 0],
                            [4098, 0.5, 0.5],
                            [0, 0, 0],
                        ],
                        wp.vec3d,
                    )
                    weights = np.array(
                        [
                            [0, 3968, 8, 2],
                            [0, 3968, 8, 2],
                            [0, 3968, 0, 0],
                            [0, math.sqrt(3), 0, 0],
                            [0, 0, 0, 0],
                            [0, 0, 0, 0],
                            [0, 0, 0, 0],
                        ],
                        dtype=float,
                    )
                    data = np.array([20.0, 0.25, 3.0, 2.0])
                    rho = wp.array(data, wp.float64, device=dev, requires_grad=True)
                    projection, work = rad.material_projection(index, starts, ends, rho)
                    np.testing.assert_allclose(
                        projection.numpy(), np.c_[weights.sum(1), weights @ data], atol=1e-11, rtol=1e-13
                    )
                    self.assertLess(int(work.numpy()[0, 0]), 100)
                    self.assertEqual(int(work.numpy()[0, 1]), 8)
                    paths = rad.trace_material(index, starts, ends)
                    out = wp.empty(len(starts), wp.float64, device=dev, requires_grad=True)
                    seed = np.arange(1, len(starts) + 1, dtype=float)
                    with wp.Tape() as tape:
                        wp.launch(_transmission, len(starts), [paths, rho], [out], device=dev)
                    tape.backward(grads={out: array(seed, wp.float64)})
                    expected = np.exp(-(weights @ data) / 4096)
                    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-13)
                    np.testing.assert_allclose(
                        rho.grad.numpy(), -(seed * expected) @ weights / 4096, atol=1e-12, rtol=1e-13
                    )

    def test_last_signed_voxel_and_empty_rays(self):
        for dev in wp.get_devices():
            last = 2**31
            origin = wp.array([[last - 4096, 0, 0]], wp.vec3i, device=dev)
            e = wp.empty(0, wp.vec3i, device=dev)
            empty = (e, wp.empty(0, wp.vec2i, device=dev))
            f = mat.tiled_material(
                ((origin, wp.array([[0, 1]], wp.vec2i, device=dev)), empty, empty),
                sv.build_blocks(e, "hash"),
                wp.empty(0, int, device=dev),
                1,
            )
            index = rad.prepare_traversal(f)
            rho = wp.ones(1, wp.float64, device=dev)
            starts = wp.array([[last, 0.125, 0.25], [last, 0.125, 0.25], [last + 1, 0, 0]], wp.vec3d, device=dev)
            ends = wp.array([[last - 1.5, 0.125, 0.25], [last, 1.5, 0.25], [last - 4, 0, 0]], wp.vec3d, device=dev)
            result, _ = rad.material_projection(index, starts, ends, rho)
            np.testing.assert_array_equal(result.numpy(), [[1.5, 1.5], [0, 0], [4, 4]])
            distant = wp.array([[1e20, 0.25, 0.25]], wp.vec3d, device=dev)
            with self.assertRaisesRegex(ValueError, "resolve"):
                rad.trace_material(index, distant, ends[:1])
            empty_rays = wp.empty(0, wp.vec3d, device=dev)
            paths = rad.trace_material(index, empty_rays, empty_rays)
            self.assertEqual(paths.offsets.numpy().tolist(), [0])

    def test_subnormal_segment_in_active_root(self):
        for dev in wp.get_devices():
            origin = wp.zeros(1, wp.vec3i, device=dev)
            empty = (wp.empty(0, wp.vec3i, device=dev), wp.empty(0, wp.vec2i, device=dev))
            field = mat.tiled_material(
                ((origin, wp.array([[0, 1]], wp.vec2i, device=dev)), empty, empty),
                sv.build_blocks(empty[0], "hash"),
                wp.empty(0, int, device=dev),
                1,
            )
            distance = 2.0**-1040
            starts = wp.zeros(1, wp.vec3d, device=dev)
            ends = wp.array([[distance, 0, 0]], wp.vec3d, device=dev)
            integral, _ = rad.material_projection(
                rad.prepare_traversal(field), starts, ends, wp.ones(1, wp.float64, device=dev)
            )
            np.testing.assert_array_equal(integral.numpy(), [[distance, distance]])

    def test_unrepresentable_input_strides(self):
        for device in wp.get_devices():
            empty = wp.empty(0, wp.vec3i, device=device)
            no_data = (empty, wp.empty(0, wp.vec2i, device=device))
            field = mat.tiled_material(
                (no_data,) * 3, sv.build_blocks(empty, "hash"), wp.empty(0, int, device=device), 2
            )
            index = rad.prepare_traversal(field)
            rays = wp.zeros(2, wp.vec3d, device=device)
            rho = wp.ones(2, wp.float64, device=device)

            def wide(a):
                # Only the descriptor is inspected. The device must never read this view.
                return wp.array(ptr=a.ptr, shape=a.shape, strides=(2**31,), dtype=a.dtype, device=a.device)

            with self.assertRaisesRegex(ValueError, "stride"):
                rad.trace_material(index, wide(rays), rays)
            with self.assertRaisesRegex(ValueError, "stride"):
                rad.material_projection(index, rays, rays, wide(rho))
            with self.assertRaisesRegex(ValueError, "stride"):
                mat.material_integral(wp.ones(2, wp.int64, device=device), wide(rho))
            origins = wp.zeros(2, wp.vec3i, device=device)
            entries = wp.zeros(2, wp.vec2i, device=device)
            with self.assertRaisesRegex(ValueError, "stride"):
                mat.tiled_material(((wide(origins), entries), no_data, no_data), field.leaves, field.rows, 2)
