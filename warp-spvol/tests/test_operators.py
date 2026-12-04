# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import itertools
import unittest

import numpy as np
import warp as wp

from warp_spvol._src.field import value_field
from warp_spvol._src.grid import build_blocks
from warp_spvol._src.operators import csg, morphology, sdf_shell


def _reference_filter(a, radius, shape, minimum):
    """Dense valid-region oracle using translated windows directly."""
    n = np.array(a.shape) - 2 * radius
    windows = []
    for d in itertools.product(range(2 * radius + 1), repeat=3):
        if shape == "ball" and sum((i - radius) ** 2 for i in d) > radius**2:
            continue
        windows.append(a[tuple(slice(i, i + length) for i, length in zip(d, n, strict=True))])
    return (np.minimum if minimum else np.maximum).reduce(windows)


@wp.kernel
def _shell(phi: wp.array[float], shell: wp.array[float]):
    i = wp.tid()
    shell[i] = sdf_shell(phi[i], -2.5, 1.0)


class TestOperators(unittest.TestCase):
    def test_shell_inner_and_outer_distances(self):
        for device in wp.get_devices():
            phi = wp.array([-4.0, -2.5, -1.5, 0.5, 1.0, 2.0], dtype=float, device=device, requires_grad=True)
            shell = wp.empty_like(phi, requires_grad=True)
            with wp.Tape() as tape:
                wp.launch(_shell, len(phi), [phi], [shell], device=device)
            tape.backward(grads={shell: wp.ones_like(shell)})
            np.testing.assert_array_equal(shell.numpy(), [1.5, 0.0, -1.0, -0.5, 0.0, 1.0])
            np.testing.assert_array_equal(phi.grad.numpy(), [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])

    def test_csg_signed_background_transform_and_gradient(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=str(device), layout=layout):
                    coord = wp.array([[0, 0, 0]], dtype=wp.vec3i, device=device)
                    grid = build_blocks(coord, layout)
                    # B is an affine ramp; a half-voxel shift crosses a signed tile at x == -1.
                    x = np.indices((8,) * 3, dtype=np.float32)[0]
                    a = value_field(grid, wp.full(512, 1.75, float, device=device, requires_grad=True), 6.0)
                    b = value_field(
                        grid,
                        wp.array(x.ravel(), device=device, requires_grad=True),
                        6.0,
                        tile_signs=wp.array([-1], dtype=wp.int8, device=device),
                        tile_origin=(-1, 0, 0),
                        tile_shape=(1, 1, 1),
                    )
                    shift = wp.transform(wp.vec3(-0.5, 0, 0), wp.quat(0, 0, 0, 1))
                    shifted = x - 0.5
                    shifted[0] = -3.0
                    for op, ref in [
                        ("union", np.minimum(1.75, shifted)),
                        ("intersection", np.maximum(1.75, shifted)),
                        ("difference", np.maximum(1.75, -shifted)),
                    ]:
                        np.testing.assert_array_equal(csg(a, b, grid, op, target_to_b=shift).numpy(), ref.ravel())
                    with wp.Tape() as tape:
                        result = csg(a, b, grid, "union")
                    tape.backward(grads={result: wp.ones_like(result)})
                    np.testing.assert_array_equal(a.values.grad.numpy(), (x.ravel() > 1.75).astype(np.float32))
                    np.testing.assert_array_equal(b.values.grad.numpy(), (x.ravel() < 1.75).astype(np.float32))

    def test_fractional_transform_at_large_origin(self):
        ramp = np.indices((8, 8, 8), dtype=np.float32)[0]
        for device in wp.get_devices():
            grid = build_blocks(wp.array([[2**25, 0, 0]], dtype=wp.vec3i, device=device), "hash")
            a = value_field(grid, wp.full(512, 10, float, device=device), 10)
            b = value_field(grid, wp.array(ramp.ravel(), device=device), 0)
            transform = wp.transform(wp.vec3(0.25, 0, 0), wp.quat_identity())
            c = csg(a, b, grid, "union", target_to_b=transform)
            np.testing.assert_allclose(c.numpy().reshape(ramp.shape)[:-1], ramp[:-1] + 0.25)

    def test_morphology_matches_dense_signed_extension(self):
        radius = 2
        rng = np.random.default_rng(708)
        source = rng.normal(size=(16, 8, 8)).astype(np.float32)
        # Left and right signed inactive tiles abut the active slab.
        pad = 2 * radius
        dense = np.pad(source, ((pad, pad),) * 3, constant_values=3)
        dense[:pad, pad:-pad, pad:-pad] = -3
        leaves = [[-1, 0, 0], [0, 0, 0]]
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=str(device), layout=layout):
                    grid = build_blocks(wp.array(leaves, dtype=wp.vec3i, device=device), layout)
                    field = value_field(
                        grid,
                        wp.array(source.ravel(), device=device),
                        3,
                        tile_signs=wp.array([-1], dtype=wp.int8, device=device),
                        tile_origin=(-2, 0, 0),
                        tile_shape=(1, 1, 1),
                    )
                    for shape, (operation, stages) in itertools.product(
                        ("box", "ball"),
                        [("dilate", [True]), ("erode", [False]), ("open", [False, True]), ("close", [True, False])],
                    ):
                        with self.subTest(operation=operation, shape=shape):
                            ref = dense
                            for minimum in stages:
                                ref = _reference_filter(ref, radius, shape, minimum)
                            if len(stages) == 1:
                                ref = ref[radius:-radius, radius:-radius, radius:-radius]
                            result = morphology(field, operation, radius, shape=shape)
                            np.testing.assert_array_equal(result.values.numpy(), ref.ravel())
                    np.testing.assert_array_equal(morphology(field, "close", radius=0).values.numpy(), source.ravel())

    def test_morphology_value_adjoint(self):
        # Each window contains a unique minimum along +x, including the staged box passes.
        x, y, z = np.indices((8,) * 3, dtype=np.float32)
        source = -x + 0.01 * y - 0.0001 * z
        p = (4, 4, 4)
        seed = np.zeros(source.shape, np.float32)
        seed[p] = 1.0
        for device in wp.get_devices():
            grid = build_blocks(wp.zeros(1, wp.vec3i, device=device), "hash")
            for shape, winner in (("box", (6, 2, 6)), ("ball", (6, 4, 4))):
                field = value_field(grid, wp.array(source.ravel(), device=device, requires_grad=True), 3)
                with wp.Tape() as tape:
                    out = morphology(field, "dilate", 2, shape=shape)
                tape.backward(grads={out.values: wp.array(seed.ravel(), device=device)})
                expected = np.zeros_like(seed)
                expected[winner] = 1.0
                np.testing.assert_array_equal(field.values.grad.numpy(), expected.ravel())

    def test_filter_at_opposite_int32_limits(self):
        # The active leaf at INT_MAX must not wrap around to the negative boundary.
        leaves = [[-268435456, 0, 0], [268435455, 0, 0]]
        values = np.ones((2, 8, 8, 8), np.float32)
        values[1, -1] = -10
        for device in wp.get_devices():
            grid = build_blocks(wp.array(leaves, dtype=wp.vec3i, device=device), "hash")
            field = value_field(grid, wp.array(values.ravel(), device=device), 1)
            for shape in ("box", "ball"):
                out = morphology(field, "dilate", 1, shape=shape)
                np.testing.assert_array_equal(out.values.numpy()[:512], 1)
