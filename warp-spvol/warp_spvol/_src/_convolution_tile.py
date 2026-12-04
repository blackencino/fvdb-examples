# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Cooperative channel mixing for wide trainable CUDA convolutions."""

import warp as wp


@wp.func
def _present(value: float, row: int, count: int):
    if wp.uint32(row) < wp.uint32(count):
        return value
    return 0.0


@wp.func
def _valid_output(rank: int, i: int, count: int):
    if i < count:
        return rank
    return -1


@wp.kernel
def cross_correlate_tiled(
    stencil: wp.array2d[int],
    features: wp.array2d[float],
    weights: wp.array3d[float],
    bias: wp.array[float],
    has_bias: bool,
    out: wp.array2d[float],
):
    row, c = wp.tid()
    total = wp.tile_zeros(shape=(16, 16), dtype=float)
    lanes = wp.tile_arange(16, dtype=int)
    for tap in range(stencil.shape[1]):
        ids = wp.tile_load(stencil, shape=(16, 1), offset=(row * 16, tap))
        # A zero-padded stencil cell would gather row zero and corrupt its
        # adjoint if a discarded output lane multiplied a nonfinite weight.
        indices = wp.tile_map(_valid_output, wp.tile_reshape(ids, shape=(16,)), lanes, out.shape[0] - row * 16)
        product = wp.tile_zeros(shape=(16, 16), dtype=float)
        for part in range((features.shape[1] + 15) // 16):
            x = wp.tile_load_indexed(features, indices, shape=(16, 16), offset=(0, part * 16))
            w = wp.tile_load(weights[tap], shape=(16, 16), offset=(part * 16, c * 16))
            wp.tile_matmul(x, w, product)
        # Zero-padded gather lanes may multiply a nonfinite weight. Discard
        # the entire tap for those rows, as in the scalar sparse sum.
        ids_column = wp.tile_reshape(indices, shape=(16, 1))
        total += wp.tile_map(_present, product, wp.tile_broadcast(ids_column, shape=(16, 16)), features.shape[0])
    if has_bias:
        b = wp.tile_load(bias, shape=(16,), offset=(c * 16,))
        total += wp.tile_broadcast(b, shape=(16, 16))
    wp.tile_store(out, total, offset=(row * 16, c * 16))
