# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest import mock

import numpy as np
import warp as wp

from warp_spvol._src.field import (
    IndexMap,
    ValueField,
    index_map,
    sample_indexed,
    sample_indexed_2d,
    sample_value,
    value_field,
)
from warp_spvol._src.grid import build_blocks, build_grid


@wp.kernel
def _scalar(field: ValueField, q: wp.array[wp.vec3], out: wp.array[float]):
    i = wp.tid()
    out[i] = sample_value(field, q[i])


@wp.kernel
def _features(view: IndexMap, values: wp.array[float], q: wp.array[wp.vec3], out: wp.array[float]):
    i = wp.tid()
    out[i] = sample_indexed(view, values, q[i])


@wp.kernel
def _tensor(
    view: IndexMap, indices: wp.array[wp.vec2i], values: wp.array2d[float], q: wp.array[wp.vec3], out: wp.array[float]
):
    i = wp.tid()
    out[i] = sample_indexed_2d(view, indices, values, q[i])


class TestField(unittest.TestCase):
    def test_borrowed_arrays_validate_actual_strides(self):
        for dev in wp.get_devices():
            grid = build_blocks(wp.zeros(1, wp.vec3i, device=dev))
            values = wp.array(np.arange(1024), float, device=dev)[::2]
            signs = wp.array([1, 0, -1, 0], wp.int8, device=dev)[::2]
            rows = wp.array(np.tile([2, -1], 512), int, device=dev)[::2]

            field = value_field(grid, values, 4, tile_signs=signs, tile_shape=(2, 1, 1))
            view = index_map(grid, 1, rows)
            q = wp.array([[0, 0, 1], [8, 0, 0]], wp.vec3, device=dev)
            out = wp.empty(len(q), float, device=dev)
            wp.launch(_scalar, len(q), [field, q], [out], device=dev)
            np.testing.assert_array_equal(out.numpy(), [2, -4])
            wp.launch(_features, len(q), [view, wp.array([1, 2, 3], float, device=dev), q], [out], device=dev)
            np.testing.assert_array_equal(out.numpy(), [3, 2])
            with mock.patch.object(wp, "launch", side_effect=AssertionError("invalid view reached a kernel")):
                for array in (values, signs):
                    with mock.patch.object(array, "strides", (2**31,)):
                        with self.assertRaisesRegex(ValueError, "byte stride"):
                            value_field(grid, values, 4, tile_signs=signs, tile_shape=(2, 1, 1))
                with mock.patch.object(rows, "strides", (-(2**31) - 4,)):
                    with self.assertRaisesRegex(ValueError, "byte stride"):
                        index_map(grid, 1, rows)

    def test_value_activity_signed_tiles_and_leaf_seam(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(layout=layout, device=str(device)):
                    leaves = wp.array([[-1, 0, 0], [0, 0, 0]], dtype=wp.vec3i, device=device)
                    flags = np.zeros(1024, np.int32)
                    flags[[448, 512]] = 1
                    grid = build_grid(leaves, wp.array(flags, device=device), layout)
                    data = np.full(1024, 99, np.float32)
                    data[[448, 512]] = [4, 12]
                    values = wp.array(data, device=device, requires_grad=True)
                    signs = wp.array([-1, 1, -1], dtype=wp.int8, device=device)
                    field = value_field(grid, values, 2, tile_signs=signs, tile_origin=(-2, 0, 0), tile_shape=(3, 1, 1))
                    q = wp.array(
                        [[-0.75, 0, 0], [-16, 0, 0], [0, 0, 1], [14, 0, 0]],
                        dtype=wp.vec3,
                        device=device,
                        requires_grad=True,
                    )
                    out = wp.empty(len(q), float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        wp.launch(_scalar, len(q), [field, q], [out], device=device)
                    tape.backward(grads={out: wp.ones_like(out)})
                    np.testing.assert_array_equal(out.numpy(), [6, -2, -2, 2])
                    np.testing.assert_array_equal(values.grad.numpy()[[448, 512]], [0.75, 0.25])
                    self.assertEqual(q.grad.numpy()[0, 0], 8)

    def test_indexed_and_tensor_gradients(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(layout=layout, device=str(device)):
                    leaves = wp.array([[0, 0, 0]], dtype=wp.vec3i, device=device)
                    flags = np.zeros(512, bool)
                    flags[[0, 64]] = True
                    grid = build_grid(leaves, wp.array(flags, device=device), layout)
                    mapping = index_map(grid, 2, wp.array([2, 0], dtype=int, device=device))
                    self.assertEqual(mapping.feature_count, 3)
                    q = wp.array(
                        [[0.25, 0, 0], [1.25, 0, 0], [-4, 0, 0]], dtype=wp.vec3, device=device, requires_grad=True
                    )
                    features = wp.array([-2, 0, 6], dtype=float, device=device, requires_grad=True)
                    out = wp.empty(len(q), float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        wp.launch(_features, len(q), [mapping, features, q], [out], device=device)
                    tape.backward(grads={out: wp.ones_like(out)})
                    np.testing.assert_array_equal(out.numpy(), [4, 0, 6])
                    np.testing.assert_array_equal(features.grad.numpy(), [1, 0, 2])
                    np.testing.assert_array_equal(q.grad.numpy()[:, 0], [-8, 8, 0])
                    ij = wp.array([[1, 0], [0, 1], [1, 1]], dtype=wp.vec2i, device=device)
                    feat2 = wp.array([[7, 9], [-2, 6]], dtype=float, device=device, requires_grad=True)
                    out2 = wp.empty_like(out, requires_grad=True)
                    with wp.Tape() as tape2:
                        wp.launch(_tensor, len(q), [mapping, ij, feat2, q], [out2], device=device)
                    tape2.backward(grads={out2: wp.ones_like(out2)})
                    np.testing.assert_array_equal(out2.numpy(), out.numpy())
                    np.testing.assert_array_equal(feat2.grad.numpy(), [[0, 0], [1, 2]])

    def test_sampling_outside_int32_lattice(self):
        for device in wp.get_devices():
            leaves = wp.array([[-268435456, 0, 0]], dtype=wp.vec3i, device=device)
            grid = build_blocks(leaves, "hash")
            field = value_field(grid, wp.ones(512, float, device=device), 2)
            mapping = index_map(grid, 512)
            # Valid INT_MIN and two unrepresentable lattice coordinates.
            q = wp.array([[-(2**31), 0, 0], [2**31, 0, 0], [-1e20, 0, 0]], dtype=wp.vec3, device=device)
            out = wp.empty(3, float, device=device, requires_grad=True)
            wp.launch(_scalar, len(q), [field, q], [out], device=device)
            np.testing.assert_array_equal(out.numpy(), [1, 2, 2])
            feat = np.ones(513, np.float32)
            feat[-1] = 7
            features = wp.array(feat, device=device, requires_grad=True)
            with wp.Tape() as tape:
                wp.launch(_features, len(q), [mapping, features, q], [out], device=device)
            tape.backward(grads={out: wp.ones_like(out)})
            np.testing.assert_array_equal(out.numpy(), [1, 7, 7])
            self.assertEqual(features.grad.numpy()[-1], 2)
            pairs = wp.array(np.stack((np.arange(513), np.zeros(513)), axis=1), dtype=wp.vec2i, device=device)
            wp.launch(_tensor, len(q), [mapping, pairs, features.reshape((513, 1)), q], [out], device=device)
            np.testing.assert_array_equal(out.numpy(), [1, 7, 7])

    def test_constant_exterior_interpolation(self):
        q_np = np.random.default_rng(7).uniform(-3, 3, (64, 3)).astype(np.float32)
        largest = np.finfo(np.float32).max
        for device in wp.get_devices():
            grid = build_blocks(wp.empty(0, wp.vec3i, device=device))
            values = wp.array([largest], dtype=float, device=device, requires_grad=True)
            mapping = index_map(grid, 0)
            point = wp.array(q_np, dtype=wp.vec3, device=device, requires_grad=True)
            out = wp.empty(len(point), float, device=device, requires_grad=True)
            with wp.Tape() as tape:
                wp.launch(_features, len(point), [mapping, values, point], [out], device=device)
            tape.backward(grads={out: wp.ones_like(out)})
            np.testing.assert_array_equal(out.numpy(), largest)
            np.testing.assert_array_equal(point.grad.numpy(), 0)
            self.assertAlmostEqual(float(values.grad.numpy()[0]), len(point), delta=3e-4)

    def test_equal_active_values_keep_independent_adjoints(self):
        # Equal neighboring values may be eight distinct parameters.
        frac = np.array([0.137, 0.921, 0.433], np.float32)
        corners = np.indices((2, 2, 2)).reshape(3, -1).T
        weights = np.prod(np.where(corners, frac, 1 - frac), axis=1)
        for device in wp.get_devices():
            grid = build_blocks(wp.zeros(1, wp.vec3i, device=device), "hash")
            values = wp.full(512, float(np.finfo(np.float32).max), float, device=device, requires_grad=True)
            point = wp.array([frac], wp.vec3, device=device, requires_grad=True)
            out = wp.empty(1, float, device=device, requires_grad=True)
            with wp.Tape() as tape:
                wp.launch(_scalar, 1, [value_field(grid, values), point], [out], device=device)
            tape.backward(loss=out)
            np.testing.assert_array_equal(out.numpy(), np.finfo(np.float32).max)
            np.testing.assert_array_equal(point.grad.numpy(), 0)
            actual = values.grad.numpy().reshape((8, 8, 8))[:2, :2, :2].ravel()
            np.testing.assert_allclose(actual, weights, rtol=2e-6)

    def test_exact_sample_with_infinite_exterior(self):
        for device in wp.get_devices():
            leaves = wp.zeros(1, wp.vec3i, device=device)
            mask = np.zeros(512, np.int32)
            mask[0] = -3  # All signed nonzero activity flags are valid.
            grid = build_grid(leaves, wp.array(mask, device=device), "hash")
            field = value_field(grid, wp.ones(512, float, device=device), float("inf"))
            points = wp.array([[0, 0, 0], [0.5, 0, 0], [20, 0, 0]], dtype=wp.vec3, device=device)
            out = wp.empty(len(points), float, device=device)
            wp.launch(_scalar, len(points), [field, points], [out], device=device)
            np.testing.assert_array_equal(out.numpy(), [1, np.inf, np.inf])

    def test_host_validation(self):
        grid = build_grid(wp.zeros(1, wp.vec3i, device="cpu"), wp.ones(512, int, device="cpu"))
        with self.assertRaises(ValueError):
            value_field(grid, wp.empty(0, float, device="cpu"))
        with self.assertRaises(ValueError):
            value_field(
                grid,
                wp.zeros(512, float, device="cpu"),
                tile_signs=wp.zeros(1, wp.int8, device="cpu"),
                tile_shape=(1, 1, 1),
            )
        with self.assertRaises(ValueError):
            index_map(grid, -1)
        with self.assertRaises(ValueError):
            index_map(grid, 0, wp.full(512, -1, int, device="cpu"))
