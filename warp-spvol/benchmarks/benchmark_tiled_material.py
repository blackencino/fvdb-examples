# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol.examples import tiled_material as app
from warp_spvol.examples import tiled_radiograph as rad
from warp_spvol.examples.tiled_boolean import combine_material_masks
from warp_spvol.examples.tiled_compaction import compact_material


@wp.kernel
def _read(field: app.TiledMaterial, points: wp.array[wp.vec3i], out: wp.array[wp.vec2i]):
    i = wp.tid()
    out[i] = app.material_at(field, points[i])


class TiledMaterial:
    params = (["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ("layout", "device")

    def setup(self, layout, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        rng = np.random.default_rng(235)
        roots = np.array([[-4096, 0, 0], [0, 0, 0], [4096, 0, 0]], np.int32)
        mid = np.indices((3, 5, 7)).reshape(3, -1).T.astype(np.int32) * 128
        fine = mid + 16
        self.field = app.tiled_material(
            [
                (
                    wp.array(coords, wp.vec3i, device=device),
                    wp.array(np.tile(tag, (len(coords), 1)), wp.vec2i, device=device),
                )
                for coords, tag in ((roots, (1, 1)), (mid, (2, 0)), (fine, (3, 1)))
            ],
            sv.build_blocks(wp.empty(0, wp.vec3i, device=device), layout),
            wp.empty(0, int, device=device),
            4,
        )
        self.query = wp.array(rng.integers(-32, 910, (65536, 3), dtype=np.int32), wp.vec3i, device=device)
        self.out = wp.empty(len(self.query), wp.vec2i, device=device)
        weights = app.material_weights(self.field).numpy()
        np.testing.assert_array_equal(weights, [0, 3 * 4096**3 - len(mid) * 128**3, 0, len(fine) * 8**3])
        empty = (wp.empty(0, wp.vec3i, device=device), wp.empty(0, wp.vec2i, device=device))
        self.cutter = app.tiled_material(
            (
                (wp.array(roots[-1:], wp.vec3i, device=device), wp.array([[1, 1]], wp.vec2i, device=device)),
                empty,
                empty,
            ),
            self.field.leaves,
            self.field.rows,
            2,
        )
        cut = combine_material_masks(self.field, self.cutter, "difference")
        np.testing.assert_array_equal(app.material_weights(cut).numpy(), [0, weights.sum() - 4096**3])
        self.time_probe(layout, device)
        self.traversal = rad.prepare_traversal(self.field)
        yz = rng.uniform(0, 1024, (8192, 2))
        self.starts = wp.array(np.c_[np.full(len(yz), -1.0), yz], wp.vec3d, device=device)
        self.ends = wp.array(np.c_[np.full(len(yz), 4097.0), yz], wp.vec3d, device=device)
        self.density = wp.array([0.0, 1.25, 0.0, 3.0], wp.float64, device=device)
        mid_hit = (yz[:, 0] < 5 * 128) & (yz[:, 1] < 7 * 128)
        fine_hit = mid_hit & np.all((yz % 128 >= 16) & (yz % 128 < 24), axis=1)
        coarse_length = 4098 - mid_hit.astype(float) * 384
        fine_length = fine_hit.astype(float) * 24
        projected, _ = rad.material_projection(self.traversal, self.starts, self.ends, self.density)
        np.testing.assert_array_equal(
            projected.numpy(), np.c_[coarse_length + fine_length, 1.25 * coarse_length + 3 * fine_length]
        )

    def time_probe(self, layout, device):
        wp.launch(_read, len(self.query), [self.field, self.query, self.out], device=device)
        wp.synchronize_device(device)

    def time_material_weights(self, layout, device):
        app.material_weights(self.field)
        wp.synchronize_device(device)

    def time_radiograph(self, layout, device):
        rad.material_projection(self.traversal, self.starts, self.ends, self.density)
        wp.synchronize_device(device)

    def time_ray_segments(self, layout, device):
        rad.trace_material(self.traversal, self.starts, self.ends)
        wp.synchronize_device(device)

    def time_material_difference(self, layout, device):
        combine_material_masks(self.field, self.cutter, "difference")
        wp.synchronize_device(device)


class MaterialCompaction:
    params = (["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ("layout", "device")

    def setup(self, layout, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        coords = np.indices((16, 8, 8)).reshape(3, -1).T.astype(np.int32)
        row = np.repeat((coords[:, 0] % 3)[:, None], 512, axis=1)
        # Every third leaf is mixed. The remainder are uniform but distinct from the exterior.
        mixed = coords[:, 0] % 3 == 0
        row[mixed, -1] = 1
        active = row != 2
        grid = sv.build_grid(
            wp.array(coords, wp.vec3i, device=device), wp.array(active.flatten(), bool, device=device), layout
        )
        empty = (wp.empty(0, wp.vec3i, device=device), wp.empty(0, wp.vec2i, device=device))
        self.field = app.tiled_material((empty, empty, empty), grid, wp.array(row.flatten(), int, device=device), 3)
        result = compact_material(self.field)
        np.testing.assert_equal(len(result.leaves.leaf_coords), np.count_nonzero(mixed))
        np.testing.assert_array_equal(app.material_weights(result).numpy(), np.bincount(row[active], minlength=3))

    def time_compact_overrides(self, layout, device):
        compact_material(self.field)
        wp.synchronize_device(device)
