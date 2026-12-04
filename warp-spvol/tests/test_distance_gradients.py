# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Differentiate the voxelized field with respect to its input mesh."""

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _unsigned(field: sv.DistanceIndexGrid, p: wp.vec3i, out: wp.array[float]):
    out[0] = sv.read_distance(field, p)


@wp.kernel
def _signed(field: sv.ValueField, p: wp.vec3i, out: wp.array[float]):
    out[0] = sv.read_value(field, p)


@wp.kernel
def _squared(vertices: wp.array[wp.vec3], loss: wp.array[float]):
    loss[0] = sv.triangle_distance_sq(wp.vec3(0), vertices[0], vertices[1], vertices[2])


class TestDistanceGradients(unittest.TestCase):
    def test_mesh_translation(self):
        # Upper face lies at z=0.375. The two probes are strictly inside that
        # triangle's projection and on opposite sides of the closed surface.
        vertices = np.array([[-2, -2, 0.375], [5, -2, 0.375], [-2, 5, 0.375], [0, 0, -8]], np.float32)
        faces = np.array([[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]])
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                for signed, builder, query in ((True, sv.mesh_to_sdf, _signed), (False, sv.mesh_to_udf, _unsigned)):
                    with self.subTest(device=device, layout=layout, signed=signed):
                        f = wp.array(faces, wp.vec3i, device=device)
                        v = wp.array(vertices, wp.vec3, device=device, requires_grad=True)
                        reference = builder(wp.array(vertices, wp.vec3, device=device), f, 2, layout=layout)
                        with wp.Tape() as tape:
                            field = builder(v, f, 2, layout=layout)
                            loss = wp.empty(1, float, device=device, requires_grad=True)
                            wp.launch(query, 1, [field, wp.vec3i(0)], [loss], device=device)
                        tape.backward(loss)
                        np.testing.assert_allclose(field.values.numpy(), reference.values.numpy(), atol=2e-6)
                        sign = -1 if signed else 1
                        self.assertAlmostEqual(loss.numpy()[0], sign * 0.375, places=6)
                        grads = v.grad.numpy()
                        expected = np.zeros_like(vertices)
                        expected[:, 2] = sign * np.array([3, 2, 2, 0]) / 7
                        np.testing.assert_allclose(grads, expected, atol=2e-6)
                        tangent = np.array([[0.2, -0.3, 0.6], [-0.4, 0.3, 0.1], [-0.2, 0.5, -0.2], [0.4, 0, -0.1]])
                        values = []
                        for step in (-0.003, 0.003):
                            trial = wp.array(vertices + step * tangent, wp.vec3, device=device)
                            perturbed = builder(trial, f, 2, layout=layout)
                            measured = wp.empty(1, float, device=device)
                            wp.launch(query, 1, [perturbed, wp.vec3i(0)], [measured], device=device)
                            values.append(float(measured.numpy()[0]))
                        self.assertAlmostEqual(np.sum(grads * tangent), (values[1] - values[0]) / 0.006, delta=2e-4)

    def test_tie_contact_and_truncation(self):
        vertices = np.array([[0, 0, 0], [8, 0, 0], [0, 8, 0]] * 2, np.float32)
        for device in wp.get_devices():
            for z in (0, 1, 2, 3):
                with self.subTest(device=device, z=z):
                    v = wp.array(vertices, wp.vec3, device=device, requires_grad=True)
                    f = wp.array([[0, 1, 2], [3, 4, 5]], wp.vec3i, device=device)
                    loss = wp.zeros(1, float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        field = sv.mesh_to_udf(v, f, 2)
                        wp.launch(_unsigned, 1, [field, wp.vec3i(1, 2, z)], [loss], device=device)
                    tape.backward(loss)
                    expected = np.zeros_like(vertices)
                    if z == 1:
                        expected[:3, 2] = [-5 / 8, -1 / 8, -2 / 8]
                    np.testing.assert_allclose(v.grad.numpy(), expected, atol=2e-6)
                    self.assertEqual(float(loss.numpy()[0]), min(z, 2))

    def test_rounded_plane_contacts(self):
        # The last vertex is one float32 step above y + z = 0. Subtracting
        # A from C in float32 rounds that step away. The origin is outside
        # the triangle plane and its nearest point lies strictly in the face.
        near = np.array([[-1, -1, 1], [1, -1, 1], [0, 2, np.nextafter(np.float32(-2), np.float32(0))]], np.float32)
        a, b, c = near.astype(np.float64)
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal)
        distance = np.dot(a, normal)
        self.assertGreater(distance, 0.0)
        # The nonzero third-vertex displacement moves the barycentrics by
        # less than one float32 ulp away from the centroid's 1/3 weights.
        expected = np.tile(normal / 3.0, (3, 1))
        # Each integer coordinate is exactly representable. The centroid is
        # exactly zero, while float32 plane projection produces a nonzero dot.
        exact = np.array([[-465, 194, -78], [142, -237, -372], [323, 43, 450]], np.float32) / 256
        for device in wp.get_devices():
            scenarios = (
                # The nearest pair ties. Their lower ID is 1. Face 0 is twice
                # as far from the origin but has the same zero raster score.
                (sv.mesh_to_udf, _unsigned, np.vstack((near * 2, near, near)), np.arange(9).reshape(3, 3), 1, 1),
                # The genuine contact must win even if its raster score is positive.
                (sv.mesh_to_udf, _unsigned, np.vstack((near, exact)), np.arange(6).reshape(2, 3), 0, 0),
                (sv.mesh_to_udf, _unsigned, exact, [[0, 1, 2]], 0, 0),
                # Enclose the origin in a tetrahedron to exercise signed parity.
                (
                    sv.mesh_to_sdf,
                    _signed,
                    np.vstack((near, [0, 0, -3])),
                    [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]],
                    0,
                    -1,
                ),
            )
            for builder, query, points, faces, which, sign in scenarios:
                with self.subTest(device=device, builder=builder.__name__, faces=len(faces)):
                    vertices = wp.array(points, wp.vec3, device=device, requires_grad=True)
                    triangles = wp.array(faces, wp.vec3i, device=device)
                    loss = wp.empty(1, float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        field = builder(vertices, triangles, 1)
                        wp.launch(query, 1, [field, wp.vec3i(0)], [loss], device=device)
                    tape.backward(loss)
                    np.testing.assert_allclose(loss.numpy(), [sign * distance], atol=1e-14, rtol=2e-6)
                    adjoint = np.zeros_like(points)
                    if sign:
                        adjoint[3 * which : 3 * which + 3] = sign * expected
                    np.testing.assert_allclose(vertices.grad.numpy(), adjoint, atol=3e-7, rtol=2e-6)

    def test_small_triangle_has_finite_face_gradient(self):
        # The query projects strictly inside a triangle much smaller than one voxel.
        # Float32 can represent the forward distance while the division adjoint
        # of its squared plane normal may overflow.
        for device in wp.get_devices():
            for scale in (2e-4, 2e-6, 1e-14, 1e-18, 1e-32):
                with self.subTest(device=device, scale=scale):
                    vertices = np.array([[-scale, -scale, 0.25], [2 * scale, -scale, 0.25], [-scale, 2 * scale, 0.25]])
                    v = wp.array(vertices, wp.vec3, device=device, requires_grad=True)
                    f = wp.array([[0, 1, 2]], wp.vec3i, device=device)
                    loss = wp.empty(1, float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        field = sv.mesh_to_udf(v, f, 2)
                        wp.launch(_unsigned, 1, [field, wp.vec3i(0)], [loss], device=device)
                    tape.backward(loss)
                    np.testing.assert_allclose(loss.numpy(), [0.25], atol=1e-6)
                    np.testing.assert_allclose(v.grad.numpy()[:, 2], [1 / 3] * 3, atol=1e-5)
                    np.testing.assert_allclose(v.grad.numpy()[:, :2], 0.0, atol=1e-5)
                    v.grad.zero_()
                    point = wp.zeros(1, wp.vec3, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        dist, _ = sv.mesh_point_distances(v, f, point)
                    tape.backward(dist)
                    np.testing.assert_allclose(v.grad.numpy()[:, 2], [1 / 3] * 3, atol=1e-5)
                    np.testing.assert_allclose(v.grad.numpy()[:, :2], 0, atol=1e-5)
                    np.testing.assert_allclose(point.grad.numpy(), [[0, 0, -1]], atol=1e-5)
                    v.grad.zero_()
                    with wp.Tape() as tape:
                        wp.launch(_squared, 1, [v], [loss], device=device)
                    tape.backward(loss)
                    np.testing.assert_allclose(v.grad.numpy()[:, 2], [1 / 6] * 3, atol=1e-5)
                    np.testing.assert_allclose(v.grad.numpy()[:, :2], 0, atol=1e-5)
