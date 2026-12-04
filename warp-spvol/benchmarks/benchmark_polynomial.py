# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Time resident scalar field samplers on single-grid queries."""

import numpy as np
import warp as wp

import warp_spvol as sv

from . import benchmark_operators


def _query_kernel(sample):
    @wp.kernel(module="unique")
    def query(field: sv.ValueField, points: wp.array[wp.vec3], values: wp.array[float]):
        i = wp.tid()
        values[i] = sample(field, points[i])

    return query


_queries = {
    name: _query_kernel(fn)
    for name, fn in (
        ("nearest", sv.sample_nearest),
        ("linear", sv.sample_value),
        ("quadratic", sv.sample_quadratic),
        ("cubic", sv.sample_cubic),
    )
}


class PolynomialSampling:
    """Sample the same scalar field and fractional probe coordinates for all orders."""

    params = (["tree", "hash"], list(_queries), ["cpu", "cuda:0"])
    param_names = ("layout", "order", "device")

    def setup(self, layout, order, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        coords, values, _ = benchmark_operators._fixture()
        grid = sv.build_blocks(wp.array(coords, wp.vec3i, device=device), layout)
        self.field = sv.value_field(grid, wp.array(values, device=device), 4)
        probes = np.random.default_rng(807).uniform(-1, 32, size=(32768, 3)).astype(np.float32)
        slots = np.arange(len(coords)) * 7 % 512
        offsets = np.column_stack((slots >> 6, (slots >> 3) & 7, slots & 7))
        probes[: len(coords)] = 8 * coords + offsets
        self.points = wp.array(probes, wp.vec3, device=device)
        self.values = wp.empty(len(probes), float, device=device)
        self.time_query(layout, order, device)
        expected = values.reshape(-1, 512)[np.arange(len(coords)), slots]
        np.testing.assert_array_equal(self.values.numpy()[: len(coords)], expected)

    def time_query(self, layout, order, device):
        wp.launch(_queries[order], len(self.points), [self.field, self.points], [self.values], device=device)
        wp.synchronize_device(device)
