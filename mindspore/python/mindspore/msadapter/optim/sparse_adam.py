# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Masked Adam updates for dense parameters with native COO gradients."""
import math

import mindspore as ms
from mindspore import msadapter

from .optimizer import Optimizer


def _update_moment(moment, grad, values, beta):
    """Update and return the selected moment values in coalesced index order."""
    previous = moment.sparse_mask(grad).values()
    delta = (values - previous) * (1 - beta)
    moment.add_(ms.sparse_coo_tensor(grad.indices(), delta, grad.shape, is_coalesced=True))
    return previous + delta


def _update(param, grad, state, group):
    """Update only stored coordinates, including explicit zeros."""
    if not state:
        state.update(step=0, exp_avg=ms.mint.zeros_like(param), exp_avg_sq=ms.mint.zeros_like(param))
    state["step"] += 1
    if not grad._nnz():  # pylint: disable=protected-access
        return

    # Duplicate values must be summed before the second moment is computed.
    grad = grad.coalesce()
    values = grad.values()
    if group["maximize"]:
        values = -values
    beta1, beta2 = group["betas"]
    mean = _update_moment(state["exp_avg"], grad, values, beta1)
    variance = _update_moment(state["exp_avg_sq"], grad, values.square(), beta2)
    step = state["step"]
    scale = group["lr"] * math.sqrt(1 - beta2 ** step) / (1 - beta1 ** step)
    update = mean / (ms.mint.sqrt(variance) + group["eps"]) * -scale
    param.add_(ms.sparse_coo_tensor(grad.indices(), update, grad.shape, is_coalesced=True))


class SparseAdam(Optimizer):
    """Apply Adam to dense CPU parameters with sparse COO gradients in PyNative mode."""

    # Match the positional arguments of torch.optim.SparseAdam.
    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, maximize=False):
        if not (lr > 0 and eps > 0):
            raise ValueError("SparseAdam requires positive lr and eps")
        if len(betas) != 2 or not all(0 <= beta < 1 for beta in betas):
            raise ValueError("SparseAdam requires two betas in [0, 1)")
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "maximize": maximize})

    def add_param_group(self, param_group):
        """Check parameter layouts before registering the group."""
        if isinstance(param_group, dict) and "params" in param_group:
            params = param_group["params"]
            if not isinstance(params, set):
                params = [params] if isinstance(params, ms.Tensor) else list(params)
                for param in params:
                    if not isinstance(param, ms.Tensor):
                        raise TypeError("SparseAdam can only optimize tensor parameters")
                    if param.dtype in (ms.complex64, ms.complex128):
                        raise ValueError("SparseAdam requires real parameters")
                    if param.is_sparse or param.is_sparse_csr:
                        raise ValueError("SparseAdam requires dense parameters")
                param_group["params"] = params
        super().add_param_group(param_group)

    def step(self, closure=None):
        """Run the optional closure with gradients enabled and apply masked updates."""
        loss = None
        if closure is not None:
            with msadapter.enable_grad():
                loss = closure()
        with msadapter.no_grad():
            for group in self.param_groups:
                for param in group["params"]:
                    grad = param.grad
                    if grad is None:
                        continue
                    if not grad.is_sparse:
                        raise RuntimeError("SparseAdam requires sparse COO gradients")
                    if grad.shape != param.shape or grad.dtype != param.dtype:
                        raise ValueError("SparseAdam gradient shape and dtype must match the parameter")
                    _update(param, grad, self.state[param], group)
        return loss
