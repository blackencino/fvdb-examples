# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import itertools
import unittest

import numpy as np
import warp as wp

from warp_spvol import (
    ValueField,
    build_blocks,
    build_from_voxels,
    face_stencil,
    stencil_gradient,
    stencil_intersects,
    stencil_laplacian,
    value_field,
)


@wp.kernel
def _query(
    field: ValueField,
    points: wp.array[wp.vec3i],
    level: float,
    derivatives: wp.array[wp.vec4],
    crossings: wp.array[bool],
):
    i = wp.tid()
    stencil = face_stencil(field, points[i])
    g = stencil_gradient(stencil)
    derivatives[i] = wp.vec4(g[0], g[1], g[2], stencil_laplacian(stencil))
    crossings[i] = stencil_intersects(stencil, level)


def _query_points(field, points, level=0.0):
    device = field.values.device
    points = wp.array(points, wp.vec3i, device=device)
    derivatives = wp.empty(len(points), wp.vec4, device=device, requires_grad=field.values.requires_grad)
    crossings = wp.empty(len(points), bool, device=device)
    wp.launch(_query, len(points), [field, points, level], [derivatives, crossings], device=device)
    return derivatives, crossings


class TestStencils(unittest.TestCase):
    def test_quadratic_across_leaf_faces(self):
        leaves = list(itertools.product((-1, 0), repeat=3))
        local = np.indices((8, 8, 8)).reshape(3, -1).T
        points = np.array(list(itertools.product(range(-2, 3), repeat=3)))
        x, y, z = points.T
        # Mixed terms check axis ordering. The exact Laplacian is 2 - 4 + 6.
        expected = np.stack([2 * x + y, -4 * y + x + z, 6 * z + y, np.full_like(x, 4)], axis=-1)
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    grid = build_blocks(wp.array(leaves, wp.vec3i, device=device), layout)
                    x, y, z = (8 * grid.leaf_coords.numpy()[:, None, :] + local).reshape(-1, 3).T
                    values = x**2 - 2 * y**2 + 3 * z**2 + x * y + y * z
                    field = value_field(grid, wp.array(values, float, device=device))
                    derivatives, _ = _query_points(field, points)
                    np.testing.assert_array_equal(derivatives.numpy(), expected)

    def test_mask_and_signed_tiles(self):
        # Two active samples touch a signed tile with poisoned inactive payload.
        samples = {(-1, 0, 0): 2.0, (0, 0, 0): -0.5}
        points = list(itertools.product(range(-10, 2), (-1, 0, 1), (0, 1)))

        def value(p):
            return samples.get(tuple(p), -3.0 if tuple(i // 8 for i in p) == (-1, 0, 0) else 3.0)

        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    grid = build_from_voxels(wp.array(list(samples), wp.vec3i, device=device), layout)
                    leaves = list(map(tuple, grid.leaf_coords.numpy()))
                    values = np.full((len(leaves), 8, 8, 8), 123, dtype=np.float32)
                    for p, v in samples.items():
                        leaf = leaves.index(tuple(i // 8 for i in p))
                        values[(leaf, *(i % 8 for i in p))] = v
                    field = value_field(
                        grid,
                        wp.array(values.ravel(), device=device),
                        3,
                        tile_signs=wp.array([-1], wp.int8, device=device),
                        tile_origin=(-1, 0, 0),
                        tile_shape=(1, 1, 1),
                    )
                    expected = []
                    hits = []
                    level = 2.0
                    for p in points:
                        center = value(p)
                        minus = np.array([value(p - axis) for axis in np.eye(3, dtype=int)])
                        plus = np.array([value(p + axis) for axis in np.eye(3, dtype=int)])
                        expected.append([*((plus - minus) / 2), np.sum(plus + minus - 2 * center)])
                        hits.append(np.any((np.r_[minus, plus] < level) != (center < level)))
                    derivatives, crossings = _query_points(field, points, level)
                    np.testing.assert_array_equal(derivatives.numpy(), expected)
                    np.testing.assert_array_equal(crossings.numpy(), hits)

    def test_lattice_ends_and_wide_arithmetic(self):
        lo, hi = -(2**31), 2**31 - 1
        points = [[lo, 0, 0], [hi, 0, 0], [0, 0, 0]]
        max_float = np.finfo(np.float32).max
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    samples = [*points, [-1, 0, 0], [1, 0, 0]]
                    grid = build_from_voxels(wp.array(samples, wp.vec3i, device=device), layout)
                    leaves = list(map(tuple, grid.leaf_coords.numpy()))
                    values = np.zeros((len(leaves), 8, 8, 8), dtype=np.float32)
                    for (x, y, z), v in zip(samples, [7, 12, 1, -max_float, max_float], strict=True):
                        values[leaves.index((x // 8, 0, 0)), x % 8, y, z] = v
                    field = value_field(grid, wp.array(values.ravel(), device=device))
                    derivatives, _ = _query_points(field, points)
                    np.testing.assert_array_equal(
                        derivatives.numpy(),
                        np.array([[0, 0, 0, -42], [0, 0, 0, -72], [max_float, 0, 0, -6]], dtype=np.float32),
                    )

    def test_value_adjoint(self):
        weights = np.array([0.5, -2.0, 1.5, 0.25])
        points = np.array([[-1, 3, 3], [0, 3, 3]])
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    grid = build_blocks(wp.array([[-1, 0, 0], [0, 0, 0]], wp.vec3i, device=device), layout)
                    values = wp.ones(1024, float, device=device, requires_grad=True)
                    field = value_field(grid, values)
                    with wp.Tape() as tape:
                        derivatives, _ = _query_points(field, points)
                    upstream = wp.array(np.tile(weights, (2, 1)), wp.vec4, device=device)
                    tape.backward(grads={derivatives: upstream})
                    local = np.indices((8, 8, 8)).reshape(3, -1).T
                    sites = (grid.leaf_coords.numpy()[:, None, :] * 8 + local).reshape(-1, 3)
                    expected = np.zeros(len(sites))
                    for p in points:
                        expected[np.all(sites == p, axis=1)] -= 6 * weights[3]
                        for axis, e in enumerate(np.eye(3, dtype=int)):
                            expected[np.all(sites == p + e, axis=1)] += weights[3] + 0.5 * weights[axis]
                            expected[np.all(sites == p - e, axis=1)] += weights[3] - 0.5 * weights[axis]
                    measured = values.grad.numpy()
                    np.testing.assert_array_equal(measured, expected)

                    # A binary perturbation is exactly representable at this scale.
                    direction = np.random.default_rng(27).choice([-1, 1], size=1024).astype(np.float32)
                    step = 1 / 128
                    losses = []
                    for h in (-step, step):
                        perturbed = value_field(grid, wp.array(1 + h * direction, device=device))
                        probe, _ = _query_points(perturbed, points)
                        losses.append(np.sum(probe.numpy() @ weights))
                    self.assertEqual((losses[1] - losses[0]) / (2 * step), measured @ direction)
