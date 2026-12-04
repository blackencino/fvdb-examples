# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import os
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _sample(field: sv.ValueField, points: wp.array[wp.vec3i], out: wp.array[float]):
    i = wp.tid()
    out[i] = sv.read_value(field, points[i])


def _sample_at(field, points):
    device = field.values.device
    pts = wp.array(points, dtype=wp.vec3i, device=device)
    result = wp.empty(len(pts), float, device=device, requires_grad=field.values.requires_grad)
    wp.launch(_sample, len(pts), [field, pts], [result], device=device)
    return result


def _field(device, layout, leaf, width, payload, origin, signs):
    grid = sv.build_blocks(wp.array([[leaf, 0, 0]], wp.vec3i, device=device), layout)
    values = wp.full(512, float(payload), dtype=float, device=device, requires_grad=True)
    return sv.value_field(
        grid,
        values,
        width,
        tile_signs=wp.array(signs, wp.int8, device=device),
        tile_origin=(origin, 0, 0),
        tile_shape=(len(signs), 1, 1),
    )


def _scan_composition(root, device, layout, resolution):
    fields = []
    for name, scale, shift in (
        ("dragon", 1.0, (-0.16, -0.02, 0.02)),
        ("bunny", 0.82, (0.17, -0.02, 0.0)),
        ("buddha", 1.1, (0.02, 0.02, 0.10)),
        ("armadillo", 0.76, (0.20, -0.02, 0.16)),
    ):
        with np.load(root / f"{name}-mesh.npz") as mesh:
            p = (mesh["vertices"] * scale + np.array(shift, dtype=np.float32)) * resolution
            vertices = wp.array(p, wp.vec3, device=device)
            faces = wp.array(mesh["faces"], wp.vec3i, device=device)
        fields.append(sv.mesh_to_sdf(vertices, faces, 3, layout=layout))
    shape = sv.csg_field(fields[0], fields[1], "union")
    cutters = sv.csg_field(fields[2], fields[3], "union")
    result = sv.csg_field(shape, cutters, "difference")
    return fields, shape, cutters, result


class TestSignedBooleans(unittest.TestCase):
    def test_active_tiles_and_chained_gradients(self):
        for device in wp.get_devices():
            for layout, other_layout in (("tree", "hash"), ("hash", "tree")):
                with self.subTest(device=device, layout=layout):
                    a = _field(device, layout, 0, 4, -1.25, -3, [-1, -1, 1])
                    b = _field(device, other_layout, 2, 2, -0.75, -2, [-1, 1, 1, -1, 1])
                    cutter = _field(device, layout, -2, 3, -0.5, 3, [-1])
                    pts = [[8 * x, 0, 0] for x in range(-4, 6)]
                    x, y, z = (_sample_at(f, pts).numpy() for f in (a, b, cutter))
                    for op, ref in (
                        ("union", np.minimum(x, y)),
                        ("intersection", np.maximum(x, y)),
                        ("difference", np.maximum(x, -y)),
                    ):
                        out = sv.csg_field(a, b, op)
                        self.assertEqual(out.grid.directory.tree, a.grid.directory.tree)
                        np.testing.assert_array_equal(_sample_at(out, pts).numpy(), np.clip(ref, -2, 2))
                    with wp.Tape() as tape:
                        union = sv.csg_field(a, b, "union")
                        cut = sv.csg_field(union, cutter, "difference")
                        samples = _sample_at(cut, pts)
                    tape.backward(grads={samples: wp.ones_like(samples)})
                    np.testing.assert_array_equal(samples.numpy(), np.clip(np.maximum(np.minimum(x, y), -z), -2, 2))
                    for array, expected in ((a.values.grad, 1), (b.values.grad, 1), (cutter.values.grad, -1)):
                        self.assertEqual(array.numpy()[0], expected)
                        self.assertEqual(np.count_nonzero(array.numpy()), 1)

    def test_far_components_and_missing_signs(self):
        far = 2**25
        for device in wp.get_devices():
            a = _field(device, "tree", 0, 2, -0.25, -1, [-1])
            b = _field(device, "hash", far, 3, -0.5, far + 1, [-1])
            union = sv.csg_field(a, b, "union")
            self.assertLessEqual(len(union.tile_signs), 1)
            self.assertLessEqual(len(union.grid.leaf_coords), 3)
            pts = [[p, 0, 0] for p in (-8, 0, 80, far * 8, far * 8 + 8)]
            np.testing.assert_array_equal(_sample_at(union, pts).numpy(), [-2, -0.25, 2, -0.5, -2])
            empty = sv.build_blocks(wp.empty(0, wp.vec3i, device=device), "tree")
            exterior = sv.value_field(empty, wp.empty(0, float, device=device), 2)
            for left, right in ((exterior, a), (a, exterior)):
                np.testing.assert_array_equal(
                    _sample_at(sv.csg_field(left, right, "union"), pts).numpy(), _sample_at(a, pts).numpy()
                )
                np.testing.assert_array_equal(_sample_at(sv.csg_field(left, right, "intersection"), pts).numpy(), 2)
            with self.assertRaisesRegex(ValueError, "positive"):
                sv.csg_field(sv.value_field(empty, exterior.values, 0), a, "difference")

    @unittest.skipUnless(os.environ.get("SPVOL_STUDY_DATA"), "requires the four archived Stanford meshes")
    def test_four_scan_cut(self):
        root = Path(os.environ["SPVOL_STUDY_DATA"]) / "scans"
        device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        n = 256
        points = np.random.default_rng(42).integers(-n // 2, n // 2, (32000, 3), dtype=np.int32)
        for layout in ("hash", "tree"):
            with self.subTest(layout=layout):
                fields, _, _, result = _scan_composition(root, device, layout, n)
                a, b, c, d = (_sample_at(f, points).numpy() for f in fields)
                combined = np.minimum(a, b)
                expected = np.maximum(combined, -np.minimum(c, d))
                np.testing.assert_array_equal(_sample_at(result, points).numpy(), expected)
                self.assertGreater(np.count_nonzero((combined < 0) & (expected > 0)), 100)
                self.assertGreater(np.count_nonzero(expected < 0), 100)
                vertices, faces, _ = sv.marching_cubes(result.grid, result.values)
                self.assertGreater(len(faces), 1000)
                self.assertTrue(np.isfinite(vertices.numpy()).all())
