# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import warp as wp

import warp_spvol as sv
from warp_spvol.examples import fusion


class Fusion:
    params = (["tree", "hash"], ["staged", "fused", "staged-graph", "fused-graph"], ["cpu", "cuda:0"])
    param_names = ["layout", "execution", "device"]

    def setup(self, layout, execution, device):
        if (device.startswith("cuda") and not wp.is_cuda_available()) or (
            execution.endswith("graph") and device == "cpu"
        ):
            raise NotImplementedError
        grid = sv.build_blocks(wp.zeros(1, wp.vec3i, device=device), layout)
        rng = np.random.default_rng(33)
        self.field = sv.value_field(grid, wp.array(rng.uniform(-2, 2, 512).astype(np.float32), device=device), 3)
        self.q = wp.array(rng.uniform(-1, 8, (16384, 3)).astype(np.float32), wp.vec3, device=device)
        self.out = wp.empty(len(self.q), float, device=device)
        self.scratch = wp.empty_like(self.out)
        self._launch("staged", device)
        reference = self.out.numpy()
        self._launch(execution, device)
        np.testing.assert_allclose(self.out.numpy(), reference, rtol=1e-6)
        self.graph = None
        if execution.endswith("graph"):
            with wp.ScopedCapture(device=device) as capture:
                self._launch(execution, device)
            self.graph = capture.graph
            self.out.zero_()
            self.time_shade(layout, execution, device)
            np.testing.assert_allclose(self.out.numpy(), reference, rtol=1e-6)

    def _launch(self, execution, device):
        if execution.startswith("staged"):
            wp.launch(fusion.sample, len(self.q), [self.field, self.q], [self.scratch], device=device)
            wp.launch(fusion.transfer, len(self.q), [self.scratch], [self.out], device=device)
        else:
            wp.launch(fusion.shade, len(self.q), [self.field, self.q], [self.out], device=device)

    def time_shade(self, layout, execution, device):
        if self.graph is None:
            self._launch(execution, device)
        else:
            wp.capture_launch(self.graph)
        wp.synchronize_device(device)
