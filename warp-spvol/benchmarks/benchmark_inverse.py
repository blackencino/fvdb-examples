# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import warp as wp

from warp_spvol.examples import inverse


class Inverse:
    """Time the end-to-end forward model and a vector-Jacobian product on the same inputs."""

    params = (list(inverse.PROBLEMS), ["tree", "hash"], ["cpu", "cuda:0"])
    param_names = ["problem", "layout", "device"]

    def setup(self, problem, layout, device):
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise NotImplementedError
        build = inverse.PROBLEMS[problem]
        self.simulate, truth, _, observed = build(device, layout)
        self.parameters = wp.array(truth, float, device=device, requires_grad=True)
        output = self.simulate(self.parameters)
        np.testing.assert_allclose(output.numpy(), observed, rtol=1e-5, atol=1e-6)
        self.seed = wp.ones(len(output), float, device=device)
        self.time_forward_backward(problem, layout, device)

    def time_forward_backward(self, problem, layout, device):
        self.parameters.grad.zero_()
        with wp.Tape() as tape:
            output = self.simulate(self.parameters)
        tape.backward(grads={output: self.seed})
        wp.synchronize_device(device)
