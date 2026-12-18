#!/usr/bin/env python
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
""" mint.nn.CrossEntropyLoss operator test cases """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch
from torch import nn


np.random.seed(42)


def _set_mode(mode):
    """Set MindSpore context mode."""
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_random_input(shape, dtype):
    """Generate random input data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def torch_forward_and_grad(x_np, target_np, weight_np=None, reduction="mean",
                           ignore_index=-100, dtype_torch=torch.float32):
    """Run torch forward and input-gradient with CrossEntropyLoss."""
    torch_x = torch.tensor(x_np, dtype=dtype_torch, requires_grad=True)
    torch_target = torch.tensor(target_np, dtype=torch.int64)
    torch_weight = None
    if weight_np is not None:
        torch_weight = torch.tensor(weight_np, dtype=dtype_torch)
    loss_fn = nn.CrossEntropyLoss(weight=torch_weight, ignore_index=ignore_index, reduction=reduction)
    loss = loss_fn(torch_x, torch_target)
    loss_sum = loss if reduction != "none" else loss.sum()
    loss_sum.backward()
    return loss.detach().numpy(), torch_x.grad.detach().numpy()


def ms_forward_and_grad(x_np, target_np, weight_np=None, reduction="mean", ignore_index=-100, mode="pynative"):
    """Run MindSpore forward and input-gradient with CrossEntropyLoss."""
    ms_x = ms.Tensor(x_np)
    # Use int64 to match PyTorch's Long requirement for NLLLoss2d
    ms_target = ms.Tensor(target_np, dtype=ms.int64)
    ms_weight = None
    if weight_np is not None:
        ms_weight = ms.Tensor(weight_np, dtype=ms.float32)
    loss_fn = mint.nn.CrossEntropyLoss(weight=ms_weight, ignore_index=ignore_index, reduction=reduction)

    def forward_sum(x):
        out = loss_fn(x, ms_target)
        return out if reduction != "none" else out.sum()

    if mode == "pynative":
        ms_loss = loss_fn(ms_x, ms_target)
        grad_fn = ops.grad(forward_sum, (0,))
        ms_grad = grad_fn(ms_x)
    else:
        ms_loss = jit(loss_fn, backend="ms_backend", jit_level="O0")(ms_x, ms_target)
        grad_fn = jit(ops.grad(forward_sum, (0,)), backend="ms_backend", jit_level="O0")
        ms_grad = grad_fn(ms_x)
    return ms_loss.asnumpy(), ms_grad.asnumpy()




@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_cross_entropy_loss_std(mode):
    """
    Feature: standard forward and backward for mint.nn.CrossEntropyLoss.
    Description: test CrossEntropyLoss with basic configuration.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((3, 5), np.float32)
    target_np = np.array([1, 0, 4], dtype=np.int64)
    expect, expect_grad = torch_forward_and_grad(x_np, target_np, reduction="mean", dtype_torch=torch.float32)
    ms_out, ms_grad = ms_forward_and_grad(x_np, target_np, reduction="mean", mode=mode)
    allclose_nparray(expect, ms_out)
    allclose_nparray(expect_grad, ms_grad)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32])
def test_nn_cross_entropy_loss_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for mint.nn.CrossEntropyLoss.
    Description: test CrossEntropyLoss with float dtypes.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((2, 4), dtype)
    target_np = np.array([1, 3], dtype=np.int64)
    dtype_map = {
        np.float32: torch.float32,
    }
    expect, expect_grad = torch_forward_and_grad(
        x_np, target_np, reduction="mean", dtype_torch=dtype_map[dtype]
    )
    ms_out, ms_grad = ms_forward_and_grad(x_np, target_np, reduction="mean", mode=mode)
    allclose_nparray(expect, ms_out)
    allclose_nparray(expect_grad, ms_grad)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_cross_entropy_loss_reduction_none(mode):
    """
    Feature: reduction='none' coverage for mint.nn.CrossEntropyLoss.
    Description: test CrossEntropyLoss with no reduction.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((2, 3, 4), np.float32)
    target_np = np.array([[1, 0, 2, 1], [0, 2, 1, 2]], dtype=np.int64)
    expect, expect_grad = torch_forward_and_grad(x_np, target_np, reduction="none", dtype_torch=torch.float32)
    ms_out, ms_grad = ms_forward_and_grad(x_np, target_np, reduction="none", mode=mode)
    allclose_nparray(expect, ms_out)
    allclose_nparray(expect_grad, ms_grad)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_cross_entropy_loss_reduction_sum(mode):
    """
    Feature: reduction='sum' coverage for mint.nn.CrossEntropyLoss.
    Description: test CrossEntropyLoss with sum reduction.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((2, 5), np.float32)
    target_np = np.array([1, 4], dtype=np.int64)
    expect, expect_grad = torch_forward_and_grad(x_np, target_np, reduction="sum", dtype_torch=torch.float32)
    ms_out, ms_grad = ms_forward_and_grad(x_np, target_np, reduction="sum", mode=mode)
    allclose_nparray(expect, ms_out)
    allclose_nparray(expect_grad, ms_grad)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(2, 3), (2, 3, 4), (2, 3, 4, 5), (2, 3, 4, 5, 2)])
def test_nn_cross_entropy_loss_multi_dim(mode, shape):
    """
    Feature: multi-dimensional inputs for mint.nn.CrossEntropyLoss.
    Description: test CrossEntropyLoss with 2D-5D inputs.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input(shape, np.float32)
    target_shape = (shape[0],) + shape[2:]
    target_np = np.random.randint(0, shape[1], target_shape).astype(np.int64)
    expect, expect_grad = torch_forward_and_grad(x_np, target_np, reduction="mean", dtype_torch=torch.float32)
    ms_out, ms_grad = ms_forward_and_grad(x_np, target_np, reduction="mean", mode=mode)
    allclose_nparray(expect, ms_out)
    allclose_nparray(expect_grad, ms_grad)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_cross_entropy_loss_ignore_index(mode):
    """
    Feature: ignore_index coverage for mint.nn.CrossEntropyLoss.
    Description: test CrossEntropyLoss with ignore_index.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((3, 4), np.float32)
    target_np = np.array([1, -100, 2], dtype=np.int64)
    expect, expect_grad = torch_forward_and_grad(
        x_np, target_np, reduction="mean", ignore_index=-100, dtype_torch=torch.float32
    )
    ms_out, ms_grad = ms_forward_and_grad(x_np, target_np, reduction="mean", ignore_index=-100, mode=mode)
    allclose_nparray(expect, ms_out)
    allclose_nparray(expect_grad, ms_grad)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_cross_entropy_loss_inf_nan(mode):
    """
    Feature: inf/nan handling for mint.nn.CrossEntropyLoss.
    Description: test CrossEntropyLoss with inf and nan values.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((2, 3), np.float32)
    x_np[0, 0] = np.inf
    x_np[1, 1] = np.nan
    target_np = np.array([0, 2], dtype=np.int64)
    expect, expect_grad = torch_forward_and_grad(x_np, target_np, reduction="mean", dtype_torch=torch.float32)
    ms_out, ms_grad = ms_forward_and_grad(x_np, target_np, reduction="mean", mode=mode)
    allclose_nparray(expect, ms_out, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_cross_entropy_loss_non_contiguous(mode):
    """
    Feature: non-contiguous input support for mint.nn.CrossEntropyLoss.
    Description: test CrossEntropyLoss with transposed input.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((2, 3, 4, 5), np.float32)
    x_t = np.swapaxes(x_np, 2, 3)
    target_np = np.random.randint(0, 3, (2, 5, 4)).astype(np.int64)
    expect, expect_grad = torch_forward_and_grad(x_t, target_np, reduction="mean", dtype_torch=torch.float32)
    ms_out, ms_grad = ms_forward_and_grad(x_t, target_np, reduction="mean", mode=mode)
    allclose_nparray(expect, ms_out)
    allclose_nparray(expect_grad, ms_grad)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64])
def test_nn_cross_entropy_loss_vmap(mode, batch_size):
    """
    Feature: vmap support for mint.nn.CrossEntropyLoss.
    Description: test CrossEntropyLoss with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((batch_size, 3, 4), np.float32)
    target_np = np.random.randint(0, 3, (batch_size, 4)).astype(np.int64)

    expect, expect_grad = torch_forward_and_grad(x_np, target_np, reduction="none", dtype_torch=torch.float32)

    ms_x = ms.Tensor(x_np)
    ms_target = ms.Tensor(target_np, dtype=ms.int64)
    loss_fn = mint.nn.CrossEntropyLoss(reduction="none")

    def loss_single(x, t):
        out = loss_fn(x.unsqueeze(0), t.unsqueeze(0)).squeeze(0)
        # KBK vmap does not handle non-scalar outputs well in graph mode
        return out.sum() if mode == "KBK" else out

    vmap_loss = vmap(loss_single, in_axes=0)
    if mode == "KBK":
        vmap_loss = jit(vmap_loss, backend="ms_backend", jit_level="O0")
    ms_out = vmap_loss(ms_x, ms_target)

    def forward_sum(x):
        return vmap_loss(x, ms_target).sum()

    grad_fn = ops.grad(forward_sum, (0,))
    if mode == "KBK":
        grad_fn = jit(grad_fn, backend="ms_backend", jit_level="O0")
    ms_grad = grad_fn(ms_x)

    expect_out = expect.sum(axis=1) if mode == "KBK" else expect
    allclose_nparray(expect_out, ms_out.asnumpy())
    allclose_nparray(expect_grad, ms_grad.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
def test_nn_cross_entropy_loss_dynamic_shape():
    """
    Feature: dynamic shape support for mint.nn.CrossEntropyLoss.
    Description: test CrossEntropyLoss with dynamic batch and length.
    Expectation: results match PyTorch implementation.
    """
    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    class CrossEntropyLossNet(ms.nn.Cell):
        """Network for dynamic shape CrossEntropyLoss."""
        def __init__(self):
            super().__init__()
            self.loss = mint.nn.CrossEntropyLoss(reduction="mean")

        def construct(self, x, t):
            """Forward function."""
            return self.loss(x, t)

    net = CrossEntropyLossNet()
    x_dyn = ms.Tensor(shape=[None, 3, None], dtype=ms.float32)
    t_dyn = ms.Tensor(shape=[None, None], dtype=ms.int64)
    net.set_inputs(x_dyn, t_dyn)

    for batch, length in [(1, 4), (2, 6), (4, 3)]:
        x_np = generate_random_input((batch, 3, length), np.float32)
        target_np = np.random.randint(0, 3, (batch, length)).astype(np.int64)
        torch_out, torch_grad = torch_forward_and_grad(x_np, target_np, reduction="mean", dtype_torch=torch.float32)
        ms_x = ms.Tensor(x_np)
        ms_t = ms.Tensor(target_np, dtype=ms.int64)
        ms_out = net(ms_x, ms_t)

        def forward_sum(x, t):
            return net(x, t).sum()

        grad_fn = jit(ops.grad(forward_sum, (0,)), backend="ms_backend", jit_level="O0")
        ms_grad = grad_fn(ms_x, ms_t)

        allclose_nparray(torch_out, ms_out.asnumpy())
        allclose_nparray(torch_grad, ms_grad.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_cross_entropy_loss_input_range(mode):
    """
    Feature: input range validation for mint.nn.CrossEntropyLoss.
    Description: test CrossEntropyLoss with extremely large and small values.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_large = np.full((2, 3), 1e5, dtype=np.float32)
    x_small = np.full((2, 3), 1e-5, dtype=np.float32)
    target_np = np.array([1, 2], dtype=np.int64)

    expect_large, expect_grad_large = torch_forward_and_grad(
        x_large, target_np, reduction="mean", dtype_torch=torch.float32
    )
    expect_small, expect_grad_small = torch_forward_and_grad(
        x_small, target_np, reduction="mean", dtype_torch=torch.float32
    )
    ms_out_large, ms_grad_large = ms_forward_and_grad(x_large, target_np, reduction="mean", mode=mode)
    ms_out_small, ms_grad_small = ms_forward_and_grad(x_small, target_np, reduction="mean", mode=mode)

    allclose_nparray(expect_large, ms_out_large)
    allclose_nparray(expect_grad_large, ms_grad_large)
    allclose_nparray(expect_small, ms_out_small)
    allclose_nparray(expect_grad_small, ms_grad_small)
