# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Wavefront output used by the mesh examples."""

from pathlib import Path


def write_obj(path, vertices, faces):
    """Write an indexed triangle mesh in Wavefront OBJ format."""
    with Path(path).open("w", encoding="ascii") as output:
        for x, y, z in vertices:
            output.write(f"v {x:.9g} {y:.9g} {z:.9g}\n")
        for a, b, c in faces + 1:
            output.write(f"f {a} {b} {c}\n")
