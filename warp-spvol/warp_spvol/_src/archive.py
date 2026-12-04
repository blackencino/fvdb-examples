# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Portable single-grid NPZ archives of logical leaves, activity and payloads."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import BinaryIO

import numpy as np
import warp as wp

from warp_spvol._src.field import IndexMap, ValueField, index_map, value_field
from warp_spvol._src.grid import Grid, build_blocks, build_grid


def save_archive(
    path: str | os.PathLike | BinaryIO,
    source: Grid | ValueField | IndexMap,
    *,
    features: wp.array | None = None,
    compressed: bool = True,
) -> None:
    """Save ordered leaves, logical activity, and an optional field or index payload.

    Index maps may include a one- to four-dimensional array of numeric scalar
    features with at least feature_count leading rows. Version 1 stores logical
    data, allowing either directory layout to be selected on reload. Warp copies
    resident arrays to the host for this operation. A path is replaced atomically
    once writing succeeds. File-like objects are written at their current position.
    """
    if isinstance(source, Grid.instance_type):
        kind, grid = "grid", source
    elif isinstance(source, ValueField.instance_type):
        kind, grid = "value", source.grid
    elif isinstance(source, IndexMap.instance_type):
        kind, grid = "index", source.grid
    else:
        raise TypeError("source must be a Grid, ValueField or IndexMap")
    arrays = {
        "format": np.array("warp-spvol-1"),
        "kind": np.array(kind),
        "layout": np.array("tree" if grid.directory.tree else "hash"),
        "leaves": grid.leaf_coords.numpy().astype("<i4", copy=False),
    }
    # Each row is 512 activity bits, least significant bit at the lowest z.
    # An empty bitmap denotes fully active leaves.
    arrays["activity"] = grid.masks.numpy().astype("<u4", copy=False).view(np.uint8).reshape(-1, 64)
    if kind == "value":
        arrays.update(
            values=source.values.numpy(),
            background=np.asarray(source.background, np.float32),
            tile_signs=source.tile_signs.numpy(),
            tile_origin=np.asarray(tuple(source.tile_origin), np.int32),
            tile_shape=np.asarray(tuple(source.tile_shape), np.int32),
        )
        if source._negative_slots is not None and len(source._negative_slots):
            arrays["negative_slots"] = source._negative_slots.numpy().astype("<u4", copy=False)
    if kind == "index":
        arrays.update(
            background_row=np.asarray(source.background_row, np.int32), active_rows=source.active_rows.numpy()
        )
    if features is not None:
        if kind != "index":
            raise ValueError("features require an IndexMap")
        if not isinstance(features, wp.array) or features.device != grid.leaf_coords.device:
            raise ValueError("features must be a Warp array on the grid device")
        if features.shape[0] < source.feature_count:
            raise ValueError("feature tensor has too few leading rows for this index map")
        dtype = np.dtype(wp.dtype_to_numpy(features.dtype))
        if dtype.kind not in "buif":
            raise ValueError("features must have a numeric scalar dtype")
        if features.dtype == wp.bfloat16:
            # NumPy's standard scalar dtypes do not encode bfloat16. Preserve the
            # bits even when optional ml_dtypes is installed on just one machine.
            arrays["feature_dtype"] = np.array("bfloat16")
            arrays["features"] = features.view(wp.uint16).numpy()
        elif wp.dtype_from_numpy(dtype) == features.dtype:
            arrays["features"] = features.numpy()
        else:
            raise ValueError("features must have a numeric scalar dtype")
    writer = np.savez_compressed if compressed else np.savez
    if hasattr(path, "write"):
        writer(path, **arrays)
        return
    target = Path(path)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", delete=False) as stream:
        pending = Path(stream.name)
        try:
            writer(stream, **arrays)
            stream.close()
            os.replace(pending, target)
        finally:
            pending.unlink(missing_ok=True)


def _array(archive, name: str, dtype, shape: tuple) -> np.ndarray:
    data = archive[name]
    if data.dtype.newbyteorder("=") != np.dtype(dtype) or len(shape) != data.ndim:
        raise ValueError(f"invalid dtype or rank in archive member {name!r}")
    if any(size is not None and size != actual for size, actual in zip(shape, data.shape, strict=True)):
        raise ValueError(f"invalid shape in archive member {name!r}")
    return data.astype(dtype, copy=False)


def _text(archive, key):
    data = archive[key]
    if data.dtype.kind != "U" or data.shape != ():
        raise ValueError(f"invalid archive member {key!r}")
    return data.item()


def load_archive(
    path: str | os.PathLike | BinaryIO, *, device=None, layout: str | None = None, requires_grad: bool = False
) -> tuple[Grid | ValueField | IndexMap, wp.array | None]:
    """Rebuild an NPZ archive on the requested device, optionally changing directory layout.

    Returns the stored Grid, ValueField or IndexMap and the optional feature tensor.
    Integer topology and addressing arrays are discrete. requires_grad allocates
    gradients on restored floating-point value or feature arrays.
    """
    with np.load(path, allow_pickle=False) as archive:
        required = {"format", "kind", "layout", "leaves", "activity"}
        keys = set(archive.files)
        if len(keys) != len(archive.files) or not required <= keys or _text(archive, "format") != "warp-spvol-1":
            raise ValueError("invalid warp-spvol-1 archive")
        kind = _text(archive, "kind")
        allowed = set()
        if kind == "value":
            required.update({"values", "background", "tile_signs", "tile_origin", "tile_shape"})
            allowed.add("negative_slots")
        elif kind == "index":
            required.update({"active_rows", "background_row"})
            allowed.update(("features", "feature_dtype"))
        elif kind != "grid":
            raise ValueError("unknown archive kind")
        if not required <= keys or not keys <= required | allowed:
            raise ValueError("archive members do not match the declared kind")
        saved_layout = _text(archive, "layout")
        if saved_layout not in ("tree", "hash"):
            raise ValueError("invalid stored directory layout")
        target_layout = saved_layout if layout is None else layout
        leaves = wp.array(_array(archive, "leaves", np.int32, (None, 3)), dtype=wp.vec3i, device=device)
        activity = _array(archive, "activity", np.uint8, (None, 64))
        if len(activity) == 0:
            grid = build_blocks(leaves, target_layout)
        elif len(activity) == len(leaves):
            flags = np.unpackbits(activity, bitorder="little").view(np.bool_)
            grid = build_grid(leaves, wp.array(flags, device=device), target_layout)
        else:
            raise ValueError("activity must have one bitmap row per leaf")
        if kind == "grid":
            return grid, None
        if kind == "value":
            values = _array(archive, "values", np.float32, (len(leaves) * 512,))
            field = value_field(
                grid,
                wp.array(values, device=device, requires_grad=requires_grad),
                float(_array(archive, "background", np.float32, ()).item()),
                tile_signs=wp.array(_array(archive, "tile_signs", np.int8, (None,)), device=device),
                tile_origin=_array(archive, "tile_origin", np.int32, (3,)),
                tile_shape=_array(archive, "tile_shape", np.int32, (3,)),
            )
            if "negative_slots" in keys:
                words = _array(archive, "negative_slots", np.uint32, (len(leaves) * 16,))
                field._negative_slots = wp.array(words, device=device)
            return field, None
        rows = _array(archive, "active_rows", np.int32, (None,))
        bg = _array(archive, "background_row", np.int32, ()).item()
        mapping = index_map(grid, bg, wp.array(rows, device=device) if rows.size else None)
        features = None
        bfloat = "feature_dtype" in keys
        if bfloat and ("features" not in keys or _text(archive, "feature_dtype") != "bfloat16"):
            raise ValueError("invalid external feature dtype")
        if "features" in keys:
            payload = archive["features"]
            if not (
                1 <= payload.ndim <= 4 and payload.dtype.kind in "buif" and payload.shape[0] >= mapping.feature_count
            ):
                raise ValueError("invalid external feature tensor")
            native_dtype = payload.dtype.newbyteorder("=")
            if bfloat and native_dtype != np.uint16:
                raise ValueError("bfloat16 features must contain uint16 storage bits")
            features = wp.array(
                payload.astype(native_dtype, copy=False),
                dtype=wp.bfloat16 if bfloat else wp.dtype_from_numpy(native_dtype),
                device=device,
                requires_grad=requires_grad and (bfloat or payload.dtype.kind == "f"),
            )
        return mapping, features
