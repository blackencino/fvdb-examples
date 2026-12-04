# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Shared image and point measurement loss for the inverse examples."""

from typing import Any

import warp as wp


@wp.kernel
def mean_squared_error(image: wp.array[Any], target: wp.array[Any], out: wp.array[Any]):
    i = wp.tid()
    delta = image[i] - target[i]
    wp.atomic_add(out, 0, delta * delta / type(delta)(image.shape[0]))
