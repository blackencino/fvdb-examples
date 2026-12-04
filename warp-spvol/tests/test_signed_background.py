# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import io
import unittest

import numpy as np
import warp as wp

import warp_spvol as sv


@wp.kernel
def _sample(
    field: sv.ValueField,
    quantized: sv.QuantizedField,
    xyz: wp.array[wp.vec3i],
    values: wp.array[wp.vec4],
    samples: wp.array[wp.vec2],
):
    i = wp.tid()
    p = xyz[i]
    values[i] = wp.vec4(
        sv.read_value(field, p),
        sv.read_quantized(quantized, p),
        sv.background_value(field, p),
        float(sv.voxel_index(field.grid, p)),
    )
    q = wp.vec3(p) + wp.vec3(0.0, 0.0, 0.25)
    samples[i] = wp.vec2(sv.sample_value(field, q), sv.sample_quantized(quantized, q))


class TestSignedBackground(unittest.TestCase):
    def test_masked_signs_codec_and_archive(self):
        for device in wp.get_devices():
            leaves = wp.array([[-1, 0, 0]], wp.vec3i, device=device)
            mask = np.zeros(512, np.bool_)
            mask[3] = True
            grid = sv.build_grid(leaves, wp.array(mask, device=device))
            field = sv.value_field(
                grid,
                wp.full(512, 0.5, float, device=device),
                3.0,
                tile_signs=wp.array([-1, -1], wp.int8, device=device),
                tile_origin=(-1, 0, 0),
                tile_shape=(2, 1, 1),
            )
            inside = np.zeros(16, np.uint32)
            inside[0] = (1 << 1) | (1 << 31)
            inside[-1] = 1 << 31
            field._negative_slots = wp.array(inside, device=device)
            stream = io.BytesIO()
            sv.save_archive(stream, field)
            stream.seek(0)
            restored, _ = sv.load_archive(stream, device=device, layout="hash")
            points = [[-8, 0, 0], [-8, 0, 1], [-8, 0, 2], [-8, 0, 3], [-8, 3, 7], [-1, 7, 7], [0, 0, 0], [8, 0, 0]]
            q = wp.array(points, wp.vec3i, device=device)
            for source in (field, restored):
                encoded = sv.quantize_field(source, bits=4)
                values = wp.empty(len(q), wp.vec4, device=device)
                samples = wp.empty(len(q), wp.vec2, device=device)
                wp.launch(_sample, len(q), [source, encoded, q], [values, samples], device=device)
                expected = np.array([3, -3, 3, 0.5, -3, -3, -3, 3])
                v = values.numpy()
                np.testing.assert_array_equal(v[:, 0], expected)
                np.testing.assert_array_equal(v[:, 1], expected)
                expected[3] = -3.0  # Background under an active voxel is still the leaf tile.
                np.testing.assert_array_equal(v[:, 2], expected)
                np.testing.assert_array_equal(v[:, 3], [-1, -1, -1, 0, -1, -1, -1, -1])
                mixed = samples.numpy()
                self.assertEqual(mixed[0, 0], 1.5)
                np.testing.assert_array_equal(mixed[:, 0], mixed[:, 1])

    def test_archive_of_directly_constructed_field(self):
        field = sv.ValueField()
        field.grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device="cpu"))
        field.values = wp.zeros(512, float, device="cpu")
        field.background = 1.0
        field.tile_signs = wp.empty(0, wp.int8, device="cpu")
        stream = io.BytesIO()
        sv.save_archive(stream, field)
        stream.seek(0)
        restored, _ = sv.load_archive(stream, device="cpu")
        self.assertEqual(len(restored._negative_slots), 0)
        self.assertEqual(restored.grid.active_count, 512)

    def test_archive_rejects_missized_sign_bitmap(self):
        grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device="cpu"))
        stream = io.BytesIO()
        sv.save_archive(stream, sv.value_field(grid, wp.zeros(512, float, device="cpu")))
        stream.seek(0)
        with np.load(stream) as archive:
            data = dict(archive)
        self.assertNotIn("negative_slots", data)
        for bad in (np.zeros(17, np.uint32), np.zeros(16, np.int32)):
            bad_stream = io.BytesIO()
            np.savez(bad_stream, **data, negative_slots=bad)
            bad_stream.seek(0)
            with self.assertRaises(ValueError):
                sv.load_archive(bad_stream, device="cpu")

    def test_compact_narrow_band_through_level_set_operators(self):
        center = np.array([-1.625, 2.125, -0.0625])
        radius, width = 6.75, 1.875
        local = np.indices((8,) * 3).reshape(3, -1).T
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=device, layout=layout):
                    primitive = sv.level_set_sphere(radius, center, width, device=device, layout=layout)
                    view, rows = sv.value_to_index(primitive, value_range=(-width, width), background=width)
                    compact = sv.index_to_value(view, rows)
                    compact = sv.signed_flood_fill(compact)
                    leaves = compact.grid.leaf_coords
                    sites = (8 * leaves.numpy()[:, None, :] + local).reshape(-1, 3)
                    distance = np.linalg.norm(sites - center, axis=1) - radius
                    expected = np.clip(distance, -width, width).astype(np.float32)
                    active = np.abs(expected) < width
                    self.assertEqual(int(active.sum()), compact.grid.active_count)
                    # Poison masked slots. Their only valid values come from the signed background.
                    compact.values = wp.array(np.where(active, expected, np.nan), device=device, requires_grad=True)
                    full = sv.value_field(
                        sv.build_blocks(leaves, layout),
                        wp.array(expected, device=device),
                        width,
                        tile_signs=compact.tile_signs,
                        tile_origin=tuple(compact.tile_origin),
                        tile_shape=tuple(compact.tile_shape),
                    )
                    with wp.Tape() as tape:
                        expanded = sv.materialize_blocks(compact)
                    self.assertEqual(expanded.grid.active_count, len(expected))
                    self.assertEqual(expanded.grid.directory.keys.ptr, compact.grid.directory.keys.ptr)
                    self.assertIs(sv.materialize_blocks(expanded), expanded)
                    np.testing.assert_array_equal(expanded.values.numpy(), expected)
                    seed = np.linspace(-1, 1, len(expected), dtype=np.float32)
                    tape.backward(grads={expanded.values: wp.array(seed, device=device)})
                    np.testing.assert_array_equal(compact.values.grad.numpy(), np.where(active, seed, 0))
                    velocity = wp.array([[0.31, -0.5, 1.25]], wp.vec3, device=device)
                    a = sv.advect(compact, velocity, 0.5)
                    b = sv.advect(full, velocity, 0.5)
                    np.testing.assert_array_equal(a.numpy(), b.numpy())
                    for evaluate in (
                        lambda f: sv.morphology(f, "open"),
                        lambda f: sv.mean_curvature_flow(f, 0.1, steps=2),
                        lambda f: sv.reinitialize_sdf(f, 2, iterations=2),
                        lambda f: sv.rebuild_band(f, 2, iterations=2),
                    ):
                        a, b = evaluate(compact), evaluate(full)
                        # A rebuilt band may insert identical leaves in a different storage order.
                        ca, cb = a.grid.leaf_coords.numpy(), b.grid.leaf_coords.numpy()
                        ia, ib = np.lexsort(ca.T[::-1]), np.lexsort(cb.T[::-1])
                        np.testing.assert_array_equal(ca[ia], cb[ib])
                        np.testing.assert_allclose(
                            a.values.numpy().reshape(-1, 512)[ia],
                            b.values.numpy().reshape(-1, 512)[ib],
                            atol=2e-6,
                            rtol=2e-6,
                        )
