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
"""BatchNorm3d op performance test case (mint.nn.BatchNorm3d)."""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import numpy as np
import mindspore as ms
from mindspore import mint, ops
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import pytest


def _rand(shape, dtype=np.float32):
    """Generate random test data."""
    return np.random.randn(*shape).astype(dtype)


def _ms_forward_perf(ms_bn, x):
    """MindSpore BatchNorm3d forward: warm-up then timed loop."""
    for _ in range(100):
        _ = ms_bn(x)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = ms_bn(x)
    _pynative_executor.sync()
    return time.time() - start


def _torch_forward_perf(torch_bn, x):
    """PyTorch BatchNorm3d forward: warm-up then timed loop."""
    for _ in range(100):
        _ = torch_bn(x)
    start = time.time()
    for _ in range(1000):
        _ = torch_bn(x)
    return time.time() - start


def _ms_backward_perf(ms_bn, x):
    """MindSpore BatchNorm3d backward (forward+backward cycle)."""
    def fw(inp):
        return ms_bn(inp)
    grad_fn = ops.grad(fw, (0,))
    for _ in range(100):
        _ = grad_fn(x)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = grad_fn(x)
    _pynative_executor.sync()
    return time.time() - start


def _torch_backward_perf(torch_bn, x):
    """PyTorch BatchNorm3d backward (forward+backward cycle)."""
    for _ in range(100):
        t = x.clone().requires_grad_(True)
        out = torch_bn(t)
        out.backward(torch.ones_like(out))
    start = time.time()
    for _ in range(1000):
        t = x.clone().requires_grad_(True)
        out = torch_bn(t)
        out.backward(torch.ones_like(out))
    return time.time() - start


def _make_bn_pair(num_features, w_np, b_np, rm_np, rv_np):
    """Create MS and Torch BatchNorm3d with same params (eval)."""
    ms_bn = mint.nn.BatchNorm3d(num_features=num_features, eps=1e-5, momentum=0.1)
    ms_bn.set_train(False)
    ops.assign(ms_bn.weight, ms.Tensor(w_np))
    ops.assign(ms_bn.bias, ms.Tensor(b_np))
    ops.assign(ms_bn.running_mean, ms.Tensor(rm_np))
    ops.assign(ms_bn.running_var, ms.Tensor(rv_np))
    torch_bn = torch.nn.BatchNorm3d(num_features=num_features, eps=1e-5, momentum=0.1)
    torch_bn.eval()
    torch_bn.weight.data = torch.tensor(w_np)
    torch_bn.bias.data = torch.tensor(b_np)
    torch_bn.running_mean.data = torch.tensor(rm_np)
    torch_bn.running_var.data = torch.tensor(rv_np)
    return ms_bn, torch_bn


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
@pytest.mark.parametrize("shape", [(8, 32, 8, 16, 16), (4, 64, 4, 8, 8)])
def test_batchnorm3d_forward_perf(mode, shape):
    """
    Feature: BatchNorm3d forward performance.
    Description: MindSpore vs PyTorch forward E2E.
    Expectation: ms_time - BACKGROUND_NOISE <= 1.1 * torch_time.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    np.random.seed(0)
    c = shape[1]
    x_np = _rand(shape)
    w_np = _rand((c,))
    b_np = _rand((c,))
    rm_np = _rand((c,))
    rv_np = np.abs(_rand((c,))) + 1.0
    ms_bn, torch_bn = _make_bn_pair(c, w_np, b_np, rm_np, rv_np)
    ms_x = ms.Tensor(x_np)
    torch_x = torch.tensor(x_np)
    ms_t = _ms_forward_perf(ms_bn, ms_x)
    torch_t = _torch_forward_perf(torch_bn, torch_x)
    assert np.less(ms_t - BACKGROUND_NOISE, torch_t * 1.1).all()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
@pytest.mark.parametrize("shape", [(8, 32, 8, 16, 16), (4, 64, 4, 8, 8)])
def test_batchnorm3d_backward_perf(mode, shape):
    """
    Feature: BatchNorm3d backward performance.
    Description: MindSpore vs PyTorch forward+backward cycle.
    Expectation: ms_time - BACKGROUND_NOISE <= 1.1 * torch_time.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    np.random.seed(0)
    c = shape[1]
    x_np = _rand(shape)
    w_np = _rand((c,))
    b_np = _rand((c,))
    rm_np = _rand((c,))
    rv_np = np.abs(_rand((c,))) + 1.0
    ms_bn, torch_bn = _make_bn_pair(c, w_np, b_np, rm_np, rv_np)
    ms_x = ms.Tensor(x_np)
    torch_x = torch.tensor(x_np)
    ms_t = _ms_backward_perf(ms_bn, ms_x)
    torch_t = _torch_backward_perf(torch_bn, torch_x)
    assert np.less(ms_t - BACKGROUND_NOISE, torch_t * 1.1).all()
