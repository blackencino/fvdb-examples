# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Rounding residuals for finite double-precision arithmetic."""

import warp as wp


@wp.func
def sum_error(a: wp.float64, b: wp.float64, total: wp.float64):
    """Return the exact residual of the rounded sum using FastTwoSum."""
    if wp.abs(a) < wp.abs(b):
        return a - (total - b)
    return b - (total - a)


@wp.func
def _split(x: wp.float64):
    # Dekker's split separates the high and low significand bits of a double.
    c = wp.float64(134217729.0) * x
    high = c - (c - x)
    return high, x - high


@wp.func
def product_error(x: wp.float64, y: wp.float64, product: wp.float64):
    """Recover low-order product bits when the split factors and product are finite."""
    xh, xl = _split(x)
    yh, yl = _split(y)
    return (((xh * yh - product) + xh * yl) + xl * yh) + xl * yl
