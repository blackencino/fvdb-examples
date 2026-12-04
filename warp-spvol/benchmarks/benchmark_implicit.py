# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

"""Matched resident planar ray intersections on the tree, hash and optional fVDB control."""

import importlib
import os

import numpy as np
import warp as wp

import warp_spvol as sv


class ImplicitIntersections:
    """Trace 65,536 parallel rays through a plane. Its intersections agree for both sampling models."""

    params = ["tree", "hash", "fvdb"]
    param_names = ["implementation"]

    def setup(self, implementation):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        leaves = np.indices((8, 8, 4), dtype=np.int32).reshape(3, -1).T
        local = np.indices((8, 8, 8), dtype=np.int32).reshape(3, -1).T
        samples = (leaves[:, None, :] * 8 + local).reshape(-1, 3)
        rng = np.random.default_rng(2051)
        count = 65536
        origins = np.zeros((count, 3), np.float32)
        origins[:, :2] = rng.uniform(1, 62, (count, 2))
        origins[:, 2] = -4
        origins[::4, 0] = -2
        directions = np.zeros_like(origins)
        directions[:, 2] = 1
        self.origins = wp.array(origins, wp.vec3, device=self.device)
        self.directions = wp.array(directions, wp.vec3, device=self.device)
        if implementation == "fvdb":
            try:
                fvdb = importlib.import_module("fvdb")
            except ModuleNotFoundError as error:
                if error.name != "fvdb":
                    raise
                raise NotImplementedError("install fVDB for this optional control") from error
            coords = wp.to_torch(wp.array(samples, wp.vec3i, device=self.device))
            wp.synchronize_device(self.device)
            self.native = fvdb.Grid.from_ijk(coords)
            self.values = (self.native.ijk[:, 2].float() - 15.375).contiguous()
            self.origins, self.directions = wp.to_torch(self.origins), wp.to_torch(self.directions)
        else:
            grid = sv.build_blocks(wp.array(leaves, wp.vec3i, device=self.device), implementation)
            self.field = sv.value_field(grid, wp.array(samples[:, 2] - 15.375, float, device=self.device), 40)
        result = self._trace(implementation)
        actual = result.numpy() if isinstance(result, wp.array) else result.cpu().numpy()
        np.testing.assert_allclose(actual.reshape(-1), np.where(origins[:, 0] > 0, 19.375, -1), rtol=0, atol=2e-5)

    def _trace(self, implementation, level=0.0):
        if implementation == "fvdb":
            return self.native.ray_implicit_intersection(self.origins, self.directions, self.values)
        return sv.intersect_isosurface(self.field, self.origins, self.directions, (0, 0, 0), (63, 63, 31), level)

    def time_trace(self, implementation):
        self._trace(implementation)
        wp.synchronize_device(self.device)


class SharedIsovalue:
    """Differentiate the planar depth image in one shared device isovalue."""

    params = ["tree", "hash"]
    param_names = ["layout"]

    def setup(self, layout):
        self.scene = ImplicitIntersections()
        self.scene.setup(layout)
        device = self.scene.device
        self.level = wp.full(1, 0.25, wp.float64, device=device, requires_grad=True)
        self.cotangents = wp.ones(len(self.scene.origins), wp.float64, device=device)
        self.time_trace_and_backward(layout)
        np.testing.assert_allclose(self.level.grad.numpy(), [3 * len(self.cotangents) // 4], rtol=1e-13)

    def time_trace_and_backward(self, layout):
        self.level.grad.zero_()
        with wp.Tape() as tape:
            depth = self.scene._trace(layout, self.level)
        tape.backward(grads={depth: self.cotangents})
        wp.synchronize_device(self.scene.device)


class EmptySpaceSkipping:
    """Trace through 32K empty voxels with one disjoint or intersecting signed background tile."""

    params = ["exterior", "off_ray", "on_ray"]
    param_names = ["background"]

    def setup(self, background):
        self.device = wp.get_device(os.environ.get("SPVOL_DEVICE") or None)
        grid = sv.build_blocks(wp.array([[0, 0, 0], [4096, 0, 0]], wp.vec3i, device=self.device))
        values = wp.array(np.repeat([1.0, -1.0], 512), float, device=self.device)
        tile = {}
        if background != "exterior":
            tile = {
                "tile_signs": wp.full(1, -1, wp.int8, device=self.device),
                "tile_origin": (2048, 2048 if background == "off_ray" else 0, 0),
                "tile_shape": (1, 1, 1),
            }
        self.field = sv.value_field(grid, values, 1, **tile)
        self.origins = wp.full(256, wp.vec3(0, 4, 4), device=self.device)
        self.directions = wp.full(256, wp.vec3(1, 0, 0), device=self.device)
        np.testing.assert_array_equal(self._trace().numpy(), 16383.5 if background == "on_ray" else 32767.5)

    def _trace(self):
        return sv.intersect_isosurface(self.field, self.origins, self.directions, (0, 0, 0), (32775, 7, 7))

    def time_trace(self, background):
        self._trace()
        wp.synchronize_device(self.device)
