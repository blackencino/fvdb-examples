# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import os
import unittest
from pathlib import Path

import numpy as np
import warp as wp

from warp_spvol._src._triangles import triangle_distance_sq
from warp_spvol._src.field import ValueField, read_value
from warp_spvol._src.grid import voxel_index
from warp_spvol._src.implicit import intersect_isosurface
from warp_spvol._src.voxelize import (
    DistanceIndexGrid,
    distance_index,
    mesh_point_distances,
    mesh_to_sdf,
    mesh_to_udf,
    sample_distance,
)


@wp.kernel
def _unsigned(field: DistanceIndexGrid, points: wp.array[wp.vec3], rows: wp.array[wp.int64], values: wp.array[float]):
    i = wp.tid()
    p = points[i]
    rows[i] = distance_index(field, wp.vec3i(int(wp.floor(p[0])), int(wp.floor(p[1])), int(wp.floor(p[2]))))
    values[i] = sample_distance(field, points[i])


@wp.kernel
def _signed(field: ValueField, points: wp.array[wp.vec3i], rows: wp.array[int], values: wp.array[float]):
    i = wp.tid()
    rows[i] = voxel_index(field.grid, points[i])
    values[i] = read_value(field, points[i])


@wp.kernel
def _sample_loss(field: DistanceIndexGrid, q: wp.array[wp.vec3], loss: wp.array[float]):
    loss[0] = sample_distance(field, q[0])


@wp.kernel
def _distance_loss(points: wp.array[wp.vec3], triangle: wp.array[wp.vec3], loss: wp.array[float]):
    loss[0] = triangle_distance_sq(points[0], triangle[0], triangle[1], triangle[2])


def _box(device):
    corners = np.array([[x, y, z] for x in (-15.75, 16.25) for y in (-15.75, 16.25) for z in (-15.75, 16.25)])
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    triangles = [tri for a, b, c, d in quads for tri in ((a, b, c), (a, c, d))]
    return wp.array(corners, dtype=wp.vec3, device=device), wp.array(triangles, dtype=wp.vec3i, device=device)


class TestVoxelization(unittest.TestCase):
    def test_activity_at_a_rounded_band_value(self):
        # At y=z=0 the plane is x=2+d/8 with slope dx/dz=d/8. Its
        # distance from the origin lies on either side of 2, even though
        # both closest distances round to the same stored float32 value.
        for device in wp.get_devices():
            face = wp.array([[0, 1, 2]], wp.vec3i, device=device)
            probe = wp.zeros(1, wp.vec3, device=device)
            rows = wp.empty(1, wp.int64, device=device)
            distances = wp.empty(1, float, device=device)
            for x in (np.nextafter(np.float32(2), np.float32(3)), np.nextafter(np.float32(2), np.float32(1)), 2):
                vertices = wp.array([[2, -1, -1], [2, 1, -1], [x, 0, 7]], wp.vec3, device=device)
                field = mesh_to_udf(vertices, face, 2)
                wp.launch(_unsigned, 1, [field, probe], [rows, distances], device=device)
                self.assertEqual(bool(rows.numpy()[0] > 0), x <= 2)
                self.assertEqual(distances.numpy()[0], 2)

    def test_open_triangle(self):
        for device in wp.get_devices():
            v = wp.array([[0, 0, 0], [4, 0, 0], [0, 4, 0]], dtype=wp.vec3, device=device)
            f = wp.array([[0, 1, 2]], dtype=wp.vec3i, device=device)
            p = wp.array(
                [[1, 1, -1], [1, 1, 0], [1, 1, 0.5], [1, 1, 2], [1, 1, 3], [3, 3, 0]], dtype=wp.vec3, device=device
            )
            for layout in ("tree", "hash"):
                with self.subTest(device=str(device), layout=layout):
                    field = mesh_to_udf(v, f, 2, layout=layout)
                    rows = wp.empty(len(p), wp.int64, device=device)
                    values = wp.empty(len(p), float, device=device)
                    wp.launch(_unsigned, len(p), [field, p], [rows, values], device=device)
                    np.testing.assert_allclose(values.numpy(), [1, 0, 0.5, 2, 2, np.sqrt(2)], atol=1.0e-6)
                    ids = rows.numpy()
                    self.assertEqual(ids[4], 0)
                    self.assertEqual(ids[1], ids[2])
                    self.assertGreater(ids[3], 0)
                    self.assertEqual(field.values.numpy()[0, 0], 2)
                    self.assertGreater(int(field.active_count), 0)

    def test_closed_signed_distance_and_interior_tiles(self):
        xyz = [[0, 0, 0], [40, 40, 40], [-16, 0, 0], [-15, 0, 0], [0, 0, 16], [1, 1, 17]]
        for device in wp.get_devices():
            vertices, triangles = _box(device)
            for layout in ("tree", "hash"):
                with self.subTest(device=str(device), layout=layout):
                    field = mesh_to_sdf(vertices, triangles, 1, layout=layout)
                    p = wp.array(xyz, dtype=wp.vec3i, device=device)
                    rows, values = wp.empty(len(p), int, device=device), wp.empty(len(p), float, device=device)
                    wp.launch(_signed, len(p), [field, p], [rows, values], device=device)
                    np.testing.assert_allclose(values.numpy(), [-1, 1, 0.25, -0.75, -0.25, 0.75], atol=1.0e-6)
                    np.testing.assert_array_equal(rows.numpy()[:2], [-1, -1])

    def test_empty_degenerate_invalid(self):
        for device in wp.get_devices():
            v = wp.zeros(1, wp.vec3, device=device)
            empty = wp.empty(0, wp.vec3i, device=device)
            udf = mesh_to_udf(v, empty, 2)
            self.assertEqual(int(udf.active_count), 0)
            np.testing.assert_array_equal(udf.values.numpy(), [[2]])
            self.assertEqual(mesh_to_sdf(v, empty, 2).grid.active_count, 0)
            point = mesh_to_udf(v, wp.zeros(1, wp.vec3i, device=device), 1)
            self.assertEqual(int(point.active_count), 7)
            with self.assertRaisesRegex(ValueError, "triangle index"):
                mesh_to_udf(v, wp.ones(1, wp.vec3i, device=device))
            with self.assertRaisesRegex(ValueError, "half_width"):
                mesh_to_udf(v, empty, 0)

    def test_compact_feature_page_boundary(self):
        # A ball of radius 40 has more than 2**18 lattice sites, which puts the
        # last active site's distance on the second page of external features.
        for device in wp.get_devices():
            origin = wp.zeros(1, wp.vec3, device=device)
            triangle = wp.zeros(1, wp.vec3i, device=device)
            field = mesh_to_udf(origin, triangle, 40, layout="hash")
            x, y, z = np.ogrid[-40:41, -40:41, -40:41]
            self.assertEqual(int(field.active_count), np.count_nonzero(x * x + y * y + z * z <= 1600))
            p = wp.array([[40, 0, 0], [39, 0, 0], [0, 0, 0], [40, 1, 0]], dtype=wp.vec3, device=device)
            rows, values = wp.empty(len(p), wp.int64, device=device), wp.empty(len(p), float, device=device)
            wp.launch(_unsigned, len(p), [field, p], [rows, values], device=device)
            self.assertGreater(rows.numpy()[0], 2**18)
            np.testing.assert_allclose(values.numpy(), [40, 39, 0, 40])

    def test_constant_exterior_sampling_gradient_at_integer_site(self):
        for device in wp.get_devices():
            field = mesh_to_udf(
                wp.empty(0, wp.vec3, device=device), wp.empty(0, wp.vec3i, device=device), 2, requires_grad=True
            )
            for x in (1.0, 2147483648.0, -4e15):
                with self.subTest(device=device, x=x):
                    field.values.grad.zero_()
                    q = wp.array([[x, 1, 1]], dtype=wp.vec3, device=device, requires_grad=True)
                    loss = wp.empty(1, float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        wp.launch(_sample_loss, 1, [field, q], [loss], device=device)
                    tape.backward(loss)
                    np.testing.assert_array_equal(loss.numpy(), [2])
                    np.testing.assert_array_equal(q.grad.numpy(), [[0, 0, 0]])
                    np.testing.assert_array_equal(field.values.grad.numpy(), [[1]])

    def test_triangle_distance_adjoints(self):
        for device in wp.get_devices():
            q = wp.array([[1.0, 0.5, 1.0]], dtype=wp.vec3, device=device, requires_grad=True)
            vertices = wp.array([[0, 0, 0], [4, 0, 0], [0, 4, 0]], dtype=wp.vec3, device=device, requires_grad=True)
            loss = wp.empty(1, float, device=device, requires_grad=True)
            with wp.Tape() as tape:
                wp.launch(_distance_loss, 1, [q, vertices], [loss], device=device)
            tape.backward(loss)
            np.testing.assert_allclose(q.grad.numpy(), [[0, 0, 2]], atol=1.0e-6)
            np.testing.assert_allclose(vertices.grad.numpy(), [[0, 0, -1.25], [0, 0, -0.5], [0, 0, -0.25]], atol=1.0e-6)

    def test_wide_and_collapsed_triangles(self):
        cases = [
            ([0, 0, 7e6], [[-7e6, -7e6, 0], [7e6, -7e6, 0], [0, 7e6, 0]], 4.9e13),
            ([0, 1, 0], [[-8e6, -8e6, 0], [8e6, 8e6, 0], [8e6, 8e6, 0]], 0.5),
            ([0, 0, 0], [[-1e-17, 0, 0], [1e-17, 0, 0], [-1e-17, 0, 0]], 0.0),
        ]
        for device in wp.get_devices():
            for point, tri, expected in cases:
                with self.subTest(device=device, point=point):
                    q = wp.array([point], wp.vec3, device=device)
                    vertices = wp.array(tri, wp.vec3, device=device)
                    out = wp.empty(1, float, device=device)
                    wp.launch(_distance_loss, 1, [q, vertices], [out], device=device)
                    np.testing.assert_allclose(out.numpy(), [expected], rtol=1e-6, atol=0)

    def test_collapsed_triangle_crossing_origin(self):
        # Exercise the adaptive rasterizer, not just the standalone predicate.
        for device in wp.get_devices():
            vertices = wp.array([[-1.0e-17, 0, 0], [1.0e-17, 0, 0]], wp.vec3, device=device)
            faces = wp.array([[0, 1, 0]], wp.vec3i, device=device)
            origin = wp.zeros(1, wp.vec3, device=device)
            dist = wp.empty(1, float, device=device)
            rows = wp.empty(1, wp.int64, device=device)
            field = mesh_to_udf(vertices, faces, 1)
            wp.launch(_unsigned, 1, [field, origin], [rows, dist], device=device)
            self.assertGreater(rows.numpy()[0], 0)
            np.testing.assert_array_equal(dist.numpy(), [0])

    def test_point_distance_witness_and_adjoints(self):
        vertices = np.array([[0, 0, 0], [3, 0, 0], [0, 3, 0], [0, 0, 5], [3, 0, 5], [0, 3, 5]], np.float32)
        points = np.array([[0.75, 0.75, 1], [0.5, 0.75, 4], [1, 1, 2.5], [1, 1, 0]], np.float32)
        for device in wp.get_devices():
            v = wp.array(vertices, wp.vec3, device=device, requires_grad=True)
            f = wp.array([[0, 1, 2], [3, 4, 5], [3, 4, 5]], wp.vec3i, device=device)
            q = wp.array(points, wp.vec3, device=device, requires_grad=True)
            with wp.Tape() as tape:
                distances, faces = mesh_point_distances(v, f, q)
            np.testing.assert_array_equal(faces.numpy(), [0, 1, 0, 0])
            np.testing.assert_array_equal(distances.numpy(), [1, 1, 2.5, 0])
            tape.backward(grads={distances: wp.array([1, 1, 0, 1], dtype=float, device=device)})
            np.testing.assert_allclose(q.grad.numpy(), [[0, 0, 1], [0, 0, -1], [0, 0, 0], [0, 0, 0]], atol=1e-6)
            # First face's z derivative equals the first query's negative barycentric weights.
            np.testing.assert_allclose(v.grad.numpy()[:3, 2], [-0.5, -0.25, -0.25], atol=1e-6)
            delta = np.zeros_like(vertices)
            delta[0, 2] = 0.001
            diff = []
            for moved in (vertices + delta, vertices - delta):
                values, _ = mesh_point_distances(wp.array(moved, wp.vec3, device=device), f, q)
                diff.append(values.numpy()[0])
            self.assertAlmostEqual(v.grad.numpy()[0, 2], (diff[0] - diff[1]) / 0.002, delta=5e-5)
            empty, missing = mesh_point_distances(v, wp.empty(0, wp.vec3i, device=device), q)
            self.assertTrue(np.all(np.isposinf(empty.numpy())))
            np.testing.assert_array_equal(missing.numpy(), [-1, -1, -1, -1])
            with self.assertRaisesRegex(ValueError, "index"):
                mesh_point_distances(v, wp.array([[0, 1, -1]], wp.vec3i, device=device), q)

    def test_signed_column_address_limit(self):
        # The sparse input has two tiny components. The XY sign table would
        # contain over 2**32 columns; reject it before allocating its leaf box.
        for device in wp.get_devices():
            v = wp.array([[-4096, -262144, 0], [4096, 262144, 0]], wp.vec3, device=device)
            f = wp.array([[0, 0, 0], [1, 1, 1]], wp.vec3i, device=device)
            with self.assertRaisesRegex(ValueError, "XY column addressing"):
                mesh_to_sdf(v, f, 1)

    @unittest.skipUnless(os.environ.get("SPVOL_STUDY_DATA"), "set SPVOL_STUDY_DATA for Armadillo witness probes")
    def test_scan_distance_gradients(self):
        device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        with np.load(Path(os.environ["SPVOL_STUDY_DATA"]) / "scans/armadillo-mesh.npz") as data:
            vertices = (data["vertices"] * 256).astype(np.float32)
            faces = data["faces"]
        rng = np.random.default_rng(53)
        pick = rng.choice(len(faces), 16, replace=False)
        a, b, c = vertices[faces[pick]].transpose(1, 0, 2).astype(np.float64)
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        points = ((a + b + c) / 3 + 0.07 * normal).astype(np.float32)
        v = wp.array(vertices, wp.vec3, device=device, requires_grad=True)
        f = wp.array(faces, wp.vec3i, device=device)
        q = wp.array(points, wp.vec3, device=device, requires_grad=True)
        with wp.Tape() as tape:
            d, ids = mesh_point_distances(v, f, q)
        tape.backward(grads={d: wp.ones_like(d)})
        np.testing.assert_array_equal(ids.numpy(), pick)
        np.testing.assert_allclose(d.numpy(), 0.07, atol=1e-5)
        np.testing.assert_allclose(q.grad.numpy(), normal, atol=2e-5)
        step = np.float32(0.001)
        direction = rng.uniform(-1, 1, points.shape).astype(np.float32)
        plus, minus = points + step * direction, points - step * direction
        samples = []
        for moved in (plus, minus):
            dist, owner = mesh_point_distances(v, f, wp.array(moved, wp.vec3, device=device))
            np.testing.assert_array_equal(owner.numpy(), pick)
            samples.append(dist.numpy())
        # Account for actual float32 point displacements at voxel coordinates around 100.
        pred = np.sum(q.grad.numpy() * (plus - minus), axis=1)
        np.testing.assert_allclose(samples[0] - samples[1], pred, atol=1e-7)

    def test_closed_mesh_to_depth_gradient(self):
        # Both hits see the interior of the same top triangle, from outside and
        # inside the solid. A planar signed distance interpolates exactly there.
        starts = np.array([[1.25, -1.5, 7], [1.5, -1, 1], [10, 10, 7]])
        rays = np.array([[0.0625, 0.125, -2], [-0.0625, -0.125, 1], [0, 0, -1]])
        seed = np.array([1.0, -0.4, 3.0])
        for device in wp.get_devices():
            box, faces = _box(device)
            points = box.numpy() / 4
            origins = wp.array(starts, wp.vec3d, device=device)
            directions = wp.array(rays, wp.vec3d, device=device)
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    vertices = wp.array(points, wp.vec3, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        sdf = mesh_to_sdf(vertices, faces, half_width=2, layout=layout)
                        times = intersect_isosurface(sdf, origins, directions, (-8, -8, -8), (12, 12, 12))
                    tape.backward(grads={times: wp.array(seed, wp.float64, device=device)})
                    expected = (points[1, 2] - starts[:2, 2]) / rays[:2, 2]
                    np.testing.assert_allclose(times.numpy(), [*expected, -1], rtol=0, atol=2e-7)
                    hits = starts[:2] + expected[:, None] * rays[:2]
                    u, v = ((hits[:, :2] - points[1, :2]) / (points[7, :2] - points[1, :2])).T
                    bary = np.stack([1 - u, u - v, v])
                    self.assertGreater(bary.min(), 0)
                    derivative = np.zeros_like(points)
                    derivative[[1, 5, 7], 2] = bary @ (seed[:2] / rays[:2, 2])
                    np.testing.assert_allclose(vertices.grad.numpy(), derivative, atol=3e-6)
                    distances = []
                    h = 2.0**-9
                    for dz in (-h, h):
                        moved = points.copy()
                        moved[5, 2] += dz
                        field = mesh_to_sdf(wp.array(moved, wp.vec3, device=device), faces, 2, layout=layout)
                        t = intersect_isosurface(field, origins, directions, (-8, -8, -8), (12, 12, 12)).numpy()
                        # Direct ray/plane intersection checks the observed face and
                        # visibility independently of distance rasterization and traversal.
                        a, b, c = moved[[1, 5, 7]].astype(np.float64)
                        normal = np.cross(b - a, c - a)
                        projected = ((a - starts[:2]) @ normal) / (rays[:2] @ normal)
                        np.testing.assert_allclose(t, [*projected, -1], rtol=0, atol=4e-7)
                        distances.append(float(t @ seed))
                    measured = (distances[1] - distances[0]) / (2 * h)
                    self.assertAlmostEqual(vertices.grad.numpy()[5, 2], measured, delta=2e-5)

    def test_nested_closed_shells_keep_the_cavity_outside(self):
        for device in wp.get_devices():
            box, triangles = _box(device)
            v = box.numpy()
            f = triangles.numpy()
            vertices = wp.array(np.concatenate((4 * v, v)), wp.vec3, device=device)
            # Both shells have the same winding. Odd crossing parity gives a cavity.
            faces = wp.array(np.concatenate((f, f + len(v))), wp.vec3i, device=device)
            points = wp.array([(x, 0, 0) for x in (0, 16, 17, 35, 64, 80)], wp.vec3i, device=device)
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    field = mesh_to_sdf(vertices, faces, 2, layout=layout)
                    rows = wp.empty(len(points), int, device=device)
                    values = wp.empty(len(points), float, device=device)
                    wp.launch(_signed, len(points), [field, points], [rows, values], device=device)
                    np.testing.assert_allclose(values.numpy(), [2, 0.25, -0.75, -2, -1, 2], atol=1e-5)
                    np.testing.assert_array_equal(rows.numpy()[[0, 3, 5]], -1)
