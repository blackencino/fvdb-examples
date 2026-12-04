# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import itertools
import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


def _reference(triangle, point):
    """Project onto every simplex of the triangle by constrained least squares."""
    best = np.inf
    for count in (1, 2, 3):
        for simplex in itertools.combinations(range(3), count):
            a = triangle[simplex[0]]
            edges = (triangle[list(simplex[1:])] - a).T
            uv = np.linalg.lstsq(edges, point - a, rcond=None)[0]
            w = np.zeros(3)
            w[list(simplex)] = [1 - uv.sum(), *uv]
            if w.min() >= -1e-14:
                closest = w @ triangle
                d2 = np.sum((point - closest) ** 2)
                if d2 < best:
                    best = d2
                    result = closest, w
    return result


@wp.kernel
def _segment(p: wp.array[wp.vec3], a: wp.vec3, b: wp.vec3, closest: wp.array[wp.vec3], weights: wp.array[float]):
    i = wp.tid()
    c, t = sv.closest_point_on_segment(p[i], a, b)
    closest[i] = c
    weights[i] = t


@wp.kernel
def _feature_loss(closest: wp.array[wp.vec3], weights: wp.array[wp.vec3], loss: wp.array[float]):
    i = wp.tid()
    wp.atomic_add(loss, 0, wp.dot(closest[i], wp.vec3(0.15, -0.2, 0.4)) + wp.dot(weights[i], wp.vec3(1.1, -0.6, 1.8)))


class TestProximity(unittest.TestCase):
    def test_region_membership_and_degenerate_triangles(self):
        points = np.vstack((np.random.default_rng(39).normal(size=(64, 3)), [1, 0, 0], [0, 0, 0])).astype(np.float32)
        triangles = np.array(
            [
                [[0, 0, 0], [2, 0, 0], [0, 1, 0]],
                [[0, 0, 0], [0, 0, 0], [2, 0, 0]],
                [[0, 0, 0], [2, 0, 0], [1, 0, 0]],
                [[1, 3, 2], [1, 3, 2], [1, 3, 2]],
            ],
            dtype=np.float64,
        )
        for device in wp.get_devices():
            q = wp.array(points, wp.vec3, device=device)
            # Face 1 duplicates face 0 with reversed winding; ties keep face 0.
            faces = wp.array([[0, 1, 2], [2, 1, 0]], wp.vec3i, device=device)
            for i, tri in enumerate(triangles):
                vertices = wp.array(tri, wp.vec3, device=device)
                closest, ids, weights = sv.mesh_closest_points(vertices, faces, q)
                c, w = closest.numpy(), weights.numpy()
                np.testing.assert_array_equal(ids.numpy(), 0)
                oracle = [_reference(tri, p.astype(np.float64)) for p in points]
                np.testing.assert_allclose(c, [r[0] for r in oracle], atol=2e-7)
                np.testing.assert_allclose(w @ tri, c, atol=2e-7)
                np.testing.assert_allclose(w.sum(axis=1), 1, atol=1e-7)
                self.assertTrue((w >= 0).all())
                if i == 0:
                    np.testing.assert_allclose(w, [r[1] for r in oracle], atol=2e-7)

            a, b = wp.vec3(-2, 1, 0), wp.vec3(2, 1, 0)
            result, weight = wp.empty_like(q), wp.empty(len(q), float, device=device)
            wp.launch(_segment, len(q), [q, a, b], [result, weight], device=device)
            t = np.clip((points[:, 0].astype(np.float64) + 2) / 4, 0, 1)
            np.testing.assert_allclose(weight.numpy(), t, atol=1e-7)
            np.testing.assert_allclose(
                result.numpy(), np.column_stack([-2 + 4 * t, np.ones_like(t), np.zeros_like(t)]), atol=1e-7
            )
            wp.launch(_segment, len(q), [q, a, a], [result, weight], device=device)
            np.testing.assert_array_equal(weight.numpy(), 0)
            np.testing.assert_array_equal(result.numpy(), np.broadcast_to([-2, 1, 0], points.shape))

    def test_float32_scale_and_clamped_segment_derivative(self):
        for device in wp.get_devices():
            f = wp.array([[0, 1, 2]], wp.vec3i, device=device)
            for scale in (1e-25, 1e25):
                vertices = wp.array([[0, 0, 0], [scale, 0, 0], [0, scale, 0]], wp.vec3, device=device)
                q = wp.array([[0.2 * scale, 0.3 * scale, scale]], wp.vec3, device=device)
                c, _, w = sv.mesh_closest_points(vertices, f, q)
                np.testing.assert_allclose(c.numpy()[0] / scale, [0.2, 0.3, 0.0], atol=3e-7)
                np.testing.assert_allclose(w.numpy()[0], [0.5, 0.2, 0.3], atol=3e-7)
            q = wp.array(
                [[-1.0, 1.0, 0.0], [0.8, 3.0, 0.2], [3.2, 0.5, 0.0]], wp.vec3, device=device, requires_grad=True
            )
            c, t = wp.empty_like(q), wp.empty(3, float, device=device, requires_grad=True)
            with wp.Tape() as tape:
                wp.launch(_segment, len(q), [q, wp.vec3(0.0), wp.vec3(2, 0, 0)], [c, t], device=device)
            tape.backward(grads={t: wp.ones(3, float, device=device)})
            np.testing.assert_array_equal(q.grad.numpy(), [[0, 0, 0], [0.5, 0, 0], [0, 0, 0]])

    def test_remote_corner_preserves_local_projection(self):
        # A weight around 5e-31 is material at a corner 1e30 units away.
        tri = np.array([[1e30, 0, 0], [0, 0, 0], [2, 1, 0]], np.float32)
        expected = np.array([[1, 0.25, 0], [1, 0, 0]])
        for device in wp.get_devices():
            vertices = wp.array(tri, wp.vec3, device=device)
            q = wp.array([[1, 0.25, 1], [1, -0.25, 1]], wp.vec3, device=device)
            for perm in itertools.permutations(range(3)):
                f = wp.array([perm], wp.vec3i, device=device)
                c, _, w = sv.mesh_closest_points(vertices, f, q)
                np.testing.assert_allclose(c.numpy(), expected, atol=1e-6)
                np.testing.assert_allclose(w.numpy().astype(np.float64) @ tri[list(perm)], expected, atol=1e-6)
                for differentiate in (False, True):
                    vertices.requires_grad = differentiate
                    dist, ids = sv.mesh_point_distances(vertices, f, q)
                    np.testing.assert_array_equal(ids.numpy(), 0)
                    np.testing.assert_allclose(dist.numpy(), [1.0, np.sqrt(1.0625)], atol=1e-6)
            c, w = wp.empty_like(q), wp.empty(len(q), float, device=device)
            for a, b in [(tri[0], tri[1]), (tri[1], tri[0])]:
                wp.launch(_segment, len(q), [q, wp.vec3(a), wp.vec3(b)], [c, w], device=device)
                np.testing.assert_array_equal(c.numpy(), [[1, 0, 0], [1, 0, 0]])

    def test_opposing_distant_vertices(self):
        # Two returned float32 weights of 0.5 cannot encode a one-unit
        # displacement on a 2e30-wide edge. The projected position still can.
        tri = np.array([[0, 1, 0], [-1e30, 0, 0], [1e30, 0, 0]], np.float32)
        for device in wp.get_devices():
            vertices = wp.array(tri, wp.vec3, device=device)
            q = wp.array([[1, 0.25, 1], [1, -0.25, 1], [1, 0, 0]], wp.vec3, device=device)
            for perm in itertools.permutations(range(3)):
                f = wp.array([perm], wp.vec3i, device=device)
                c, _, _ = sv.mesh_closest_points(vertices, f, q)
                np.testing.assert_allclose(c.numpy(), [[1, 0.25, 0], [1, 0, 0], [1, 0, 0]], atol=1e-6)
                for differentiate in (False, True):
                    vertices.requires_grad = differentiate
                    d, _ = sv.mesh_point_distances(vertices, f, q)
                    np.testing.assert_allclose(d.numpy(), [1.0, np.sqrt(1.0625), 0.0], atol=1e-6)
            c, w = wp.empty_like(q), wp.empty(len(q), float, device=device)
            wp.launch(_segment, len(q), [q, wp.vec3(tri[1]), wp.vec3(tri[2])], [c, w], device=device)
            np.testing.assert_array_equal(c.numpy(), [[1, 0, 0]] * 3)
            np.testing.assert_array_equal(w.numpy(), 0.5)
            length = 2.0**90
            vertices = wp.array(
                [[-1, 2, 2], [-length, -length, 0], [2 * length, 2 * length, 0]], wp.vec3, device=device
            )
            origin = np.array([0, 2.25, 1.25])
            q = wp.array([origin], wp.vec3, device=device)
            # Plane through zero with integer normal (2,-2,3). The projection is interior.
            normal = np.array([2.0, -2.0, 3.0])
            expected = origin - normal * (origin @ normal) / (normal @ normal)
            for perm in itertools.permutations(range(3)):
                f = wp.array([perm], wp.vec3i, device=device)
                c, _, _ = sv.mesh_closest_points(vertices, f, q)
                np.testing.assert_allclose(c.numpy()[0], expected, atol=2e-7)

    def test_vertex_features_and_position_gradients(self):
        tri = np.array([[-0.2, -0.1, 0.2], [2.8, 0.4, -0.3], [0.4, 2.6, 0.5]], np.float32)
        # Interior, edge and vertex neighborhoods, separated from region boundaries.
        pts = np.array([[0.8, 1.0, 1.3], [0.8, -0.8, 0.3], [3.5, 0.0, -0.4]], np.float32)

        def objective(vertices, points):
            value = 0.0
            for p in points:
                closest, w = _reference(vertices, p)
                value += closest @ [0.15, -0.2, 0.4] + w @ [1.1, -0.6, 1.8]
            return value

        inputs = [tri.astype(np.float64), pts.astype(np.float64)]
        derivatives = []
        for k, x in enumerate(inputs):
            derivative = np.empty_like(x)
            for index in np.ndindex(x.shape):
                plus = [a.copy() for a in inputs]
                minus = [a.copy() for a in inputs]
                plus[k][index] += 1e-5
                minus[k][index] -= 1e-5
                derivative[index] = (objective(*plus) - objective(*minus)) / 2e-5
            derivatives.append(derivative)
        for device in wp.get_devices():
            v = wp.array(tri, wp.vec3, device=device, requires_grad=True)
            q = wp.array(pts, wp.vec3, device=device, requires_grad=True)
            f = wp.array([[0, 1, 2]], wp.vec3i, device=device)
            loss = wp.zeros(1, float, device=device, requires_grad=True)
            with wp.Tape() as tape:
                closest, _, weights = sv.mesh_closest_points(v, f, q)
                wp.launch(_feature_loss, len(q), [closest, weights], [loss], device=device)
            tape.backward(loss)
            np.testing.assert_allclose(loss.numpy()[0], objective(*inputs), atol=5e-7)
            np.testing.assert_allclose(v.grad.numpy(), derivatives[0], atol=1e-5)
            np.testing.assert_allclose(q.grad.numpy(), derivatives[1], atol=1e-5)

    def test_empty_and_invalid(self):
        for device in wp.get_devices():
            vertices = wp.zeros(3, wp.vec3, device=device)
            points = wp.zeros(2, wp.vec3, device=device)
            faces = wp.empty(0, wp.vec3i, device=device)
            closest, ids, bary = sv.mesh_closest_points(vertices, faces, points)
            self.assertTrue(np.isnan(closest.numpy()).all())
            np.testing.assert_array_equal(ids.numpy(), -1)
            np.testing.assert_array_equal(bary.numpy(), 0)
            self.assertEqual(len(sv.mesh_closest_points(vertices, faces, points[:0])[0]), 0)
            with self.assertRaises(ValueError):
                sv.mesh_closest_points(vertices, wp.array([[0, -1, 1]], wp.vec3i, device=device), points)

    def test_equal_rounded_distances_keep_nearest_face(self):
        # The common normal distance hides the lateral distance in a float64 sum.
        # Face IDs 0 and 128 also compete in the same reduction lane.
        faces = [[0, 0, 0], [1, 1, 1], *([[0, 0, 0]] * 126), [2, 2, 2]]
        for device in wp.get_devices():
            v = wp.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], wp.vec3, device=device)
            f = wp.array(faces, wp.vec3i, device=device)
            q = wp.array([[0.8, 0, 1e30], [0.2, 0, 1e30], [0.5, 0, 1e30], [1.8, 0, 1e30]], wp.vec3, device=device)
            c, ids, _ = sv.mesh_closest_points(v, f, q)
            np.testing.assert_array_equal(ids.numpy(), [1, 0, 0, 128])
            np.testing.assert_array_equal(c.numpy()[:, 0], [1, 0, 0, 2])
