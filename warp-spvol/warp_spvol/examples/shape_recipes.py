# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Build signed box, octahedron and box-frame bands from distance functions in voxel units."""

import argparse
import math

import warp as wp

import warp_spvol as sv
from warp_spvol._src._array import _float_at_precision


@wp.func
def _box_faces(q: wp.vec3d):
    zero = wp.float64(0)
    return wp.length(wp.max(q, wp.vec3d(zero))) + wp.min(wp.max(q), zero)


@wp.func
def box_distance(p: wp.vec3d, half_size: wp.vec3d):
    return _box_faces(wp.abs(p) - half_size)


@wp.func
def frame_distance(p: wp.vec3d, half_size: wp.vec3d, edge_radius: wp.float64):
    # Each rectangular strut occupies an interval of width 2*edge_radius just inside the outer box.
    a = wp.abs(p) - half_size
    b = wp.abs(a + wp.vec3d(edge_radius)) - wp.vec3d(edge_radius)
    x = _box_faces(wp.vec3d(a[0], b[1], b[2]))
    y = _box_faces(wp.vec3d(b[0], a[1], b[2]))
    z = _box_faces(wp.vec3d(b[0], b[1], a[2]))
    return wp.min(x, wp.min(y, z))


@wp.func
def octahedron_distance(p: wp.vec3d, radius: wp.float64):
    # Reflect to the positive octant and project onto its triangular face or nearest edge.
    q = wp.abs(p)
    d = q[0] + q[1] + q[2] - radius
    if wp.float64(3) * wp.min(q) >= d:
        return d / wp.sqrt(wp.float64(3))
    if q[1] <= q[0] and q[1] <= q[2]:
        q = wp.vec3d(q[1], q[2], q[0])
    elif q[2] < q[0]:
        q = wp.vec3d(q[2], q[0], q[1])
    t = wp.clamp(wp.float64(0.5) * (q[2] - q[1] + radius), wp.float64(0), radius)
    return wp.length(wp.vec3d(q[0], q[1] - radius + t, q[2] - t))


@wp.struct
class _Shape:
    center: wp.vec3d
    half_size: wp.vec3d
    edge_radius: wp.float64
    half_width: float
    kind: int


@wp.func
def _band(p: wp.vec3i, parameters: wp.array[_Shape]):
    shape = parameters[0]
    local = wp.vec3d(p) - shape.center
    distance = wp.float64(0)
    if shape.kind == 0:
        distance = box_distance(local, shape.half_size)
    elif shape.kind == 1:
        distance = octahedron_distance(local, shape.half_size[0])
    else:
        distance = frame_distance(local, shape.half_size, shape.edge_radius)
    value = float(distance)
    support = wp.max(shape.half_width, 2.0)
    return wp.where(wp.abs(value) < support, wp.clamp(value, -shape.half_width, shape.half_width), support)


def build_shape(kind, half_size, *, center=(0, 0, 0), edge_radius=3.0, half_width=3.0, layout="tree", device=None):
    """Build a clipped float32 distance band and fill its inactive interior signs.

    Pass three axis half-lengths for a box or frame and one center-to-tip radius
    for an octahedron. The frame's twelve square struts have width twice
    edge_radius. Combining its three axis-aligned families by minimum
    preserves the surface and can underestimate depth at overlapping joints.
    A two-voxel minimum sampling extent includes all corners of a crossing
    cube. For thinner bands it retains extra saturated samples. An open range
    (-half_width, half_width) in value_to_index selects just the unsaturated ones.
    Like NanoVDB, a half-length or strut radius below 1.5 voxels gives an empty field.
    The procedural builder temporarily samples the bounded box in full.
    """
    kinds = ("box", "octahedron", "frame")
    if kind not in kinds:
        raise ValueError("kind must be box, octahedron or frame")
    size = (float(half_size),) * 3 if kind == "octahedron" else tuple(map(float, half_size))
    center = tuple(map(float, center))
    if len(size) != 3 or not all(math.isfinite(n) and n > 0 for n in size):
        raise ValueError("expected positive finite half-lengths")
    if len(center) != 3 or not all(map(math.isfinite, center)):
        raise ValueError("expected three finite center coordinates")
    if kind == "frame" and not (0 < edge_radius < math.inf):
        raise ValueError("edge_radius must be positive and finite")
    params = _Shape()
    params.center, params.half_size = wp.vec3d(*center), wp.vec3d(*size)
    params.edge_radius, params.kind = edge_radius, kinds.index(kind)
    params.half_width = _float_at_precision(half_width, wp.float32)
    if not (0 < params.half_width < math.inf):
        raise ValueError("half_width must be positive and finite in float32")
    support = max(params.half_width, 2.0)
    lower = tuple(math.floor(c - n - support) for c, n in zip(center, size, strict=True))
    upper = tuple(math.ceil(c + n + support) for c, n in zip(center, size, strict=True))
    if min(size) < 1.5 or (kind == "frame" and edge_radius < 1.5):
        lower, upper = (0, 0, 0), (-1, -1, -1)
    band = sv.field_from_function(
        _band,
        lower,
        upper,
        parameters=wp.array([params], _Shape, device=device),
        background=support,
        layout=layout,
    )
    field = sv.signed_flood_fill(band)
    field.background = params.half_width
    return field


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=("tree", "hash"), default="tree")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    options = vars(args)
    frame = build_shape("frame", (24, 20, 18), edge_radius=4, **options)
    solid = build_shape("octahedron", 16, **options)
    cutter = build_shape("box", (24, 3, 4), center=(0, 1.5, 0), **options)
    composite = sv.csg_field(frame, sv.csg_field(solid, cutter, "difference"), "union")
    mesh, faces, _ = sv.marching_cubes(composite.grid, composite.values)
    print(f"Frame and drilled octahedron: {len(mesh)} mesh vertices, {len(faces)} triangles")


if __name__ == "__main__":
    main()
