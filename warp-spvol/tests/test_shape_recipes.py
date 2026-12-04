# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol.examples.shape_recipes import build_shape


@wp.kernel
def _query(field: sv.ValueField, points: wp.array[wp.vec3i], values: wp.array[float], addresses: wp.array[wp.vec2i]):
    i = wp.tid()
    p = points[i]
    values[i] = sv.read_value(field, p)
    addresses[i] = wp.vec2i(sv.voxel_address(field.grid, p), sv.voxel_index(field.grid, p))


def _read(field, points):
    device = field.values.device
    p = wp.array(points, wp.vec3i, device=device)
    v = wp.empty(len(p), float, device=device)
    addr = wp.empty(len(p), wp.vec2i, device=device)
    wp.launch(_query, len(p), [field, p], [v, addr], device=device)
    return v.numpy(), addr.numpy()


def _box(p, lo, hi):
    closest = np.clip(p, lo, hi)
    inside = np.min(np.minimum(p - lo, hi - p), axis=1)
    return np.where(inside >= 0, -inside, np.linalg.norm(p - closest, axis=1))


def _frame(p, size, edge_radius):
    distances = []
    for axis in range(3):
        a, b = (axis + 1) % 3, (axis + 2) % 3
        for sa in (-1, 1):
            for sb in (-1, 1):
                center = np.zeros(3)
                center[[a, b]] = [sa * (size[a] - edge_radius), sb * (size[b] - edge_radius)]
                half = np.full(3, edge_radius)
                half[axis] = size[axis]
                distances.append(_box(p, center - half, center + half))
    return np.min(distances, axis=0)


def _octahedron(p, radius):
    # Outside, the Euclidean projection onto the l1 ball is soft thresholding.
    a = np.abs(p)
    ordered = np.sort(a, axis=1)[:, ::-1]
    thresholds = (np.cumsum(ordered, axis=1) - radius) / [1, 2, 3]
    rho = np.maximum(np.sum(ordered > thresholds, axis=1) - 1, 0)
    threshold = thresholds[np.arange(len(a)), rho]
    nearest = np.maximum(a - threshold[:, None], 0)
    plane = (a.sum(axis=1) - radius) / np.sqrt(3.0)
    return np.where(plane <= 0, plane, np.linalg.norm(a - nearest, axis=1))


class TestShapeRecipes(unittest.TestCase):
    def test_distances_topology_and_missing_signs(self):
        center = np.array([-16, 8, -8])
        size = np.array([40, 32, 40])
        random = np.random.default_rng(45).integers(-48, 49, (2200, 3))
        # Origin, face/edge zero, tip, deep strut and exterior.
        samples = np.vstack(([[0, 0, 0], [40, 32, 0], [40, 0, 0], [27, 19, 0], [60, 0, 0]], random))
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                for kind, half_size, ref in (
                    ("box", size, _box(samples, -size, size)),
                    ("octahedron", 40, _octahedron(samples, 40)),
                    ("frame", size, _frame(samples, size, 12)),
                ):
                    with self.subTest(device=str(device), layout=layout, shape=kind):
                        field = build_shape(
                            kind, half_size, center=center, edge_radius=12, layout=layout, device=device
                        )
                        values, addresses = _read(field, samples + center)
                        np.testing.assert_allclose(values, np.clip(ref, -3, 3), atol=2e-7)
                        np.testing.assert_array_equal(addresses[:, 1] >= 0, np.abs(ref.astype(np.float32)) < 3)
                        self.assertTrue(np.any((ref == 0) & (addresses[:, 1] >= 0)))
                        self.assertTrue(np.any((values == -3) & (addresses[:, 0] < 0)))
                        self.assertTrue(np.any((values == 3) & (addresses[:, 0] < 0)))

    def test_nested_cavity_and_meshing(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                options = {"device": device, "layout": layout}
                outer = build_shape("box", (31.25, 29.5, 32.75), **options)
                cut = build_shape("octahedron", 19.25, **options)
                shell = sv.csg_field(outer, cut, "difference")
                v, _ = _read(shell, [[0, 0, 0], [25, 0, 0], [37, 0, 0], [19, 0, 0]])
                np.testing.assert_allclose(v, [3, -3, 3, 0.25 / np.sqrt(3)], atol=2e-7)
                verts, tris, _ = sv.marching_cubes(shell.grid, shell.values)
                faces = tris.numpy()
                edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
                unique, incidence = np.unique(edges, axis=0, return_counts=True)
                np.testing.assert_array_equal(incidence, 2)
                self.assertEqual(len(verts) - len(unique) + len(tris), 4)  # Two closed genus-zero surfaces.

    def test_cutoff_and_thin_band(self):
        for kind, size, radius in (("box", (4, 4, 1.49), 2), ("octahedron", 1.49, 2), ("frame", (8, 8, 8), 1.49)):
            self.assertEqual(build_shape(kind, size, edge_radius=radius, device="cpu").grid.active_count, 0)
        with self.assertRaises(ValueError):
            build_shape("box", (4, 4, 4), half_width=0)

        width = 0.375
        for device in wp.get_devices():
            for kind, size in (("frame", (18, 14, 12)), ("octahedron", 18), ("box", (18, 14, 12))):
                field = build_shape(kind, size, half_width=width, edge_radius=4, device=device)
                p = np.array([[18, 14, 0], [18, 0, 0], [0, 0, 0], [20, 0, 0], [14, 10, 0], [17, 0, 0], [17, 13, 0]])
                if kind == "octahedron":
                    expected = _octahedron(p, 18)
                elif kind == "frame":
                    expected = _frame(p, np.array(size), 4)
                else:
                    expected = _box(p, -np.array(size), np.array(size))
                v, addr = _read(field, p)
                np.testing.assert_allclose(v, np.clip(expected, -width, width), atol=1e-7)
                with self.subTest(device=str(device), kind=kind):
                    self.assertEqual(field.background, width)
                    self.assertTrue(np.any((addr[:, 1] >= 0) & (np.abs(v) == width)))
                    view, rows = sv.value_to_index(field, value_range=(-width, width), background=width)
                    compact = sv.index_to_value(view, rows)
                    _, selected = _read(compact, p)
                    np.testing.assert_array_equal(selected[:, 1] >= 0, np.abs(expected) < width)
