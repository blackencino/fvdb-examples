# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

from warp_spvol import QuantizedField, quantize_field, read_quantized, sample_quantized
from warp_spvol._src.field import value_field
from warp_spvol._src.grid import build_blocks, build_grid, slot_coord


@wp.kernel
def _decode(field: QuantizedField, out: wp.array[float]):
    i = wp.tid()
    out[i] = read_quantized(field, slot_coord(field.grid.leaf_coords[i >> 9], i & 511))


@wp.kernel
def _sample(field: QuantizedField, q: wp.array[wp.vec3], out: wp.array[float]):
    i = wp.tid()
    out[i] = sample_quantized(field, q[i])


class TestQuantization(unittest.TestCase):
    def test_mixed_precision_and_interpolation(self):
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                with self.subTest(device=str(device), layout=layout):
                    leaves = wp.array([[-1, 0, 0], [0, 0, 0], [2, 0, 0]], dtype=wp.vec3i, device=device)
                    flags = np.ones(1536, bool)
                    flags[[2, 545]] = False
                    grid = build_grid(leaves, wp.array(flags, device=device), layout)
                    a = np.sin(np.arange(1536) * 0.15).astype(np.float32) + 4
                    a[1024:] = 3
                    a[~flags] = np.nan
                    field = value_field(grid, wp.array(a, device=device), background=-20)
                    widths = wp.array([4, 8, 16], int, device=device)
                    encoded = quantize_field(field, widths)
                    widths.zero_()
                    self.assertEqual(encoded.words.size * 4, 512 * (4 + 8 + 16) // 8)
                    out = wp.empty_like(field.values)
                    wp.launch(_decode, len(out), [encoded], [out], device=device)
                    got = out.numpy()
                    for i, width in enumerate((4, 8, 16)):
                        sl = slice(i * 512, (i + 1) * 512)
                        active = flags[sl]
                        v = a[sl][active]
                        bound = np.ptp(v) / (2 * ((1 << width) - 1))
                        np.testing.assert_allclose(got[sl][active], v, atol=float(bound) + 1e-6, rtol=0)
                    np.testing.assert_array_equal(got[~flags], -20)
                    q = wp.array([[-0.75, 0, 0], [40, 0, 0]], dtype=wp.vec3, device=device, requires_grad=True)
                    out = wp.empty(2, float, device=device, requires_grad=True)
                    with wp.Tape() as tape:
                        wp.launch(_sample, 2, [encoded, q], [out], device=device)
                    tape.backward(grads={out: wp.ones_like(out)})
                    np.testing.assert_allclose(out.numpy(), [0.75 * got[448] + 0.25 * got[512], -20], atol=1e-6)
                    np.testing.assert_allclose(q.grad.numpy()[:, 0], [got[512] - got[448], 0], atol=1e-6)

    def test_adaptive_widths_and_signed_background(self):
        rng = np.random.default_rng(15)
        limits = np.finfo(np.float32)
        patterns = ([0, 1], [0, 1, 3], [0, 1, 15], [0, 1, 255], [0, 1, 65535], [-limits.max, 1, limits.max], [9], [])
        data = np.full((len(patterns), 512), np.nan, np.float32)
        for leaf, values in enumerate(patterns):
            if len(values):
                slots = rng.choice(512, size=100, replace=False)
                data[leaf, slots] = np.resize(values, slots.shape)
        leaves = np.zeros((len(patterns), 3), dtype=np.int32)
        leaves[:, 0] = np.arange(len(patterns)) - 4
        active = np.isfinite(data)
        signs = [(-1) ** i for i in range(len(leaves))]
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                grid = build_grid(
                    wp.array(leaves, wp.vec3i, device=device), wp.array(active.ravel(), device=device), layout
                )
                values = wp.array(data.ravel(), device=device, requires_grad=True)
                field = value_field(
                    grid,
                    values,
                    7,
                    tile_origin=(-4, 0, 0),
                    tile_shape=(len(leaves), 1, 1),
                    tile_signs=wp.array(signs, wp.int8, device=device),
                )
                with wp.Tape() as tape:
                    encoded = quantize_field(field, tolerance=0)
                self.assertFalse(tape.launches)
                widths = [1, 2, 4, 8, 16, 32, 1, 1]
                np.testing.assert_array_equal(encoded.widths.numpy(), widths)
                np.testing.assert_array_equal(encoded.offsets.numpy(), np.r_[0, np.cumsum(widths)] * 16)
                out = wp.empty_like(values)
                wp.launch(_decode, len(out), [encoded], [out], device=device)
                np.testing.assert_array_equal(
                    out.numpy().reshape(data.shape), np.where(active, data, 7 * np.array(signs)[:, None])
                )
                self.assertEqual(encoded.words.size, 16 * sum(widths))

    def test_ordered_dither_and_tolerance(self):
        data = np.full(512, 0.25, np.float32)
        # These slots already round down and up at a quarter step, respectively.
        data[0], data[8] = 0.0, 1.0
        for device in wp.get_devices():
            for layout in ("tree", "hash"):
                leaves = wp.array([[127, -10, 3], [-38, 9, -257]], wp.vec3i, device=device)
                grid = build_blocks(leaves, layout)
                values = wp.array(np.tile(data, 2), device=device)
                field = value_field(grid, values)
                encoded = quantize_field(field, 1, dither=True)
                out = wp.empty_like(values)
                wp.launch(_decode, len(out), [encoded], [out], device=device)
                first, second = out.numpy().reshape(2, 512)
                np.testing.assert_array_equal(first, second)
                self.assertEqual(first.sum(), 128)
                np.testing.assert_array_equal(first[:16], [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0])
                # The same 1-bit code has a largest error of 0.75 with dithering
                # and 0.25 with nearest rounding. Width selection must use the encoder.
                nearest = quantize_field(field, tolerance=0.5)
                guarded = quantize_field(field, tolerance=0.5, dither=True)
                np.testing.assert_array_equal(nearest.widths.numpy(), [1, 1])
                np.testing.assert_array_equal(guarded.widths.numpy(), [2, 2])
                wp.launch(_decode, len(out), [guarded], [out], device=device)
                self.assertLessEqual(np.max(np.abs(out.numpy() - values.numpy())), 0.5)
                np.testing.assert_array_equal(quantize_field(field, tolerance=0, dither=True).widths.numpy(), [32, 32])

    def test_dither_uses_spatial_slot_for_masked_values(self):
        keep = np.arange(512) % 3 != 0
        keep[[0, 1]] = True
        values = np.linspace(0.11, 0.89, 512, dtype=np.float32)
        values[0], values[1] = 0, 1
        for device in wp.get_devices():
            leaf = wp.array([[-1, -127, 512]], wp.vec3i, device=device)
            dense = value_field(build_blocks(leaf), wp.array(values, device=device))
            packed = quantize_field(dense, 4, dither=True)
            out = wp.empty(512, float, device=device)
            wp.launch(_decode, len(out), [packed], [out], device=device)
            expected = np.where(keep, out.numpy(), -7.0)
            source = np.repeat(np.where(keep, values, np.nan), 2)
            grid = build_grid(leaf, wp.array(keep, device=device), "hash")
            masked = value_field(grid, wp.array(source, device=device)[::2], background=-7)
            packed = quantize_field(masked, 4, dither=True)
            wp.launch(_decode, len(out), [packed], [out], device=device)
            np.testing.assert_array_equal(out.numpy(), expected)

    def test_tolerance_precision_at_rounding_boundaries(self):
        # Two-bit reconstruction of 1 + 4 ulps has an ideal error of 2/3 ulp
        # and an actual error of one ulp after the float32 decode.
        u = 2.0**-23
        cases = [
            ([1, 1 + 4 * u, 1 + 10 * u], 0.75 * u, 4),
            ([1, 1 + 4 * u, 1 + 10 * u], u, 2),
            # Binary64 rounds 1 + 2**-100 down to 1. Exactly one of the two
            # near-zero values exceeds the budget if both map to one endpoint.
            ([-1, -(2.0**-100), 2.0**-100, 1], 1.0, 2),
            ([-1, -(2.0**-100), 2.0**-100, 1], np.nextafter(1.0, 2.0), 1),
        ]
        for device in wp.get_devices():
            grid = build_blocks(wp.zeros(1, wp.vec3i, device=device))
            for values, tolerance, bits in cases:
                field = value_field(grid, wp.array(np.resize(np.float32(values), 512), device=device))
                encoded = quantize_field(field, tolerance=tolerance)
                self.assertEqual(int(encoded.widths.numpy()[0]), bits)
            empty = value_field(build_blocks(wp.empty(0, wp.vec3i, device=device)), wp.empty(0, float, device=device))
            self.assertEqual(quantize_field(empty, tolerance=0).words.size, 0)

    def test_raw_leaf_and_position_gradient(self):
        for device in wp.get_devices():
            grid = build_blocks(wp.array([[-1, 0, 0]], wp.vec3i, device=device))
            data = np.stack(np.indices((8,) * 3), axis=-1) @ np.array([2, -3, 5])
            values = wp.array(data.astype(np.float32).ravel(), device=device, requires_grad=True)
            field = value_field(grid, values)
            q = wp.array([[-5.25, 2.5, 4.125]], wp.vec3, device=device, requires_grad=True)
            out = wp.empty(1, float, device=device, requires_grad=True)
            with wp.Tape() as tape:
                encoded = quantize_field(field, 32)
                wp.launch(_sample, 1, [encoded, q], [out], device=device)
            tape.backward(grads={out: wp.ones_like(out)})
            np.testing.assert_array_equal(encoded.words.numpy(), values.numpy().view(np.uint32))
            np.testing.assert_array_equal(out.numpy(), [2 * 2.75 - 3 * 2.5 + 5 * 4.125])
            np.testing.assert_array_equal(q.grad.numpy(), [[2, -3, 5]])
            np.testing.assert_array_equal(values.grad.numpy(), 0)

    def test_invalid_adaptive_options(self):
        grid = build_blocks(wp.zeros(1, wp.vec3i, device="cpu"))
        field = value_field(grid, wp.zeros(512, float, device="cpu"))
        for tolerance in (float("nan"), float("inf"), -1):
            with self.assertRaisesRegex(ValueError, "tolerance"):
                quantize_field(field, tolerance=tolerance)
        with self.assertRaisesRegex(ValueError, "either"):
            quantize_field(field, 8, tolerance=1)
        with self.assertRaisesRegex(ValueError, "widths"):
            quantize_field(field, 3)
        field.values.fill_(np.inf)
        with self.assertRaisesRegex(ValueError, "finite"):
            quantize_field(field, tolerance=0)

    def test_outside_lattice(self):
        for device in wp.get_devices():
            grid = build_blocks(wp.empty(0, wp.vec3i, device=device))
            encoded = quantize_field(value_field(grid, wp.empty(0, float, device=device), 2))
            q = wp.array([[-1e20, 0, 0], [2**31, 0, 0]], dtype=wp.vec3, device=device)
            out = wp.empty(len(q), float, device=device)
            wp.launch(_sample, len(q), [encoded, q], [out], device=device)
            np.testing.assert_array_equal(out.numpy(), [2, 2])

    def test_invalid_empty_and_extreme(self):
        device = "cpu"
        leaves = wp.zeros(1, wp.vec3i, device=device)
        grid = build_blocks(leaves)
        values = np.zeros(512, np.float32)
        values[:2] = [-np.finfo(np.float32).max, np.finfo(np.float32).max]
        field = value_field(grid, wp.array(values, device=device))
        enc = quantize_field(field, 4)
        out = wp.empty(512, float, device=device)
        wp.launch(_decode, 512, [enc], [out], device=device)
        np.testing.assert_array_equal(out.numpy()[:2], values[:2])
        with self.assertRaises(ValueError):
            quantize_field(field, wp.array([0], int, device=device))
        field.values.fill_(np.nan)
        with self.assertRaises(ValueError):
            quantize_field(field)
        grid = build_blocks(wp.empty(0, wp.vec3i, device=device))
        empty = quantize_field(value_field(grid, wp.empty(0, float, device=device)))
        self.assertEqual(empty.words.size, 0)
