# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""Compose trilinear sampling and an opacity transfer function into one Warp kernel."""

import warp as wp

import warp_spvol as sv


@wp.func
def opacity(phi: float):
    return wp.exp(-wp.abs(phi))


@wp.kernel
def sample(field: sv.ValueField, q: wp.array[wp.vec3], out: wp.array[float]):
    i = wp.tid()
    out[i] = sv.sample_value(field, q[i])


@wp.kernel
def transfer(samples: wp.array[float], out: wp.array[float]):
    i = wp.tid()
    out[i] = opacity(samples[i])


@wp.kernel
def shade(field: sv.ValueField, q: wp.array[wp.vec3], out: wp.array[float]):
    i = wp.tid()
    out[i] = opacity(sv.sample_value(field, q[i]))
