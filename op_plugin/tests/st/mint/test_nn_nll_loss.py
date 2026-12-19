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
"""mint.nn.NLLLoss operator test cases."""

import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import jit, mint, ops

from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def _set_mode(mode):
    """Set MindSpore running mode on CPU."""
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_random_input(shape, dtype):
    """Generate random floating-point input data."""
    return np.random.uniform(-1.0, 1.0, shape).astype(dtype)


def generate_labels(shape, num_classes):
    """Generate random int32 labels in class range."""
    return np.random.randint(0, num_classes, shape).astype(np.int32)


def nllloss_forward_func(input_tensor, target, weight=None, ignore_index=-100, reduction="mean"):
    """Run MindSpore NLLLoss forward."""
    return mint.nn.NLLLoss(weight=weight, ignore_index=ignore_index, reduction=reduction)(input_tensor, target)


def _loss_for_grad(loss, reduction):
    """Reduce loss to scalar when needed for gradient calculation."""
    return loss if reduction != "none" else loss.sum()


def torch_forward_and_grad(x_np, target_np, weight_np=None, ignore_index=-100, reduction="mean", dtype=torch.float32):
    """Run PyTorch forward and backward and return loss and input grad."""
    pt_x = torch.tensor(x_np, dtype=dtype, requires_grad=True)
    pt_target = torch.tensor(target_np, dtype=torch.int64)
    pt_weight = None if weight_np is None else torch.tensor(weight_np, dtype=dtype)
    pt_out = torch.nn.NLLLoss(weight=pt_weight, ignore_index=ignore_index, reduction=reduction)(pt_x, pt_target)
    _loss_for_grad(pt_out, reduction).backward()
    pt_out_np = pt_out.detach().float().numpy() if dtype == torch.bfloat16 else pt_out.detach().numpy()
    pt_grad_np = pt_x.grad.detach().float().numpy() if dtype == torch.bfloat16 else pt_x.grad.detach().numpy()
    return pt_out_np, pt_grad_np


def ms_forward_and_grad(
    x_np, target_np, weight_np=None, ignore_index=-100, reduction="mean", mode="pynative", ms_dtype=ms.float32
):
    """Run MindSpore forward and backward and return loss and input grad."""
    ms_x = ms.Tensor(x_np, dtype=ms_dtype)
    ms_target = ms.Tensor(target_np, dtype=ms.int64)
    ms_weight = None if weight_np is None else ms.Tensor(weight_np, dtype=ms_dtype)
    loss_cell = mint.nn.NLLLoss(weight=ms_weight, ignore_index=ignore_index, reduction=reduction)

    def forward(inp):
        return loss_cell(inp, ms_target)

    def forward_sum(inp):
        out = forward(inp)
        return _loss_for_grad(out, reduction)

    if mode == "pynative":
        ms_out = forward(ms_x)
        ms_grad = ops.grad(forward_sum, (0,))(ms_x)
    else:
        ms_out = jit(forward, backend="ms_backend", jit_level="O0")(ms_x)
        ms_grad = jit(ops.grad(forward_sum, (0,)), backend="ms_backend", jit_level="O0")(ms_x)
    return ms_out.asnumpy(), ms_grad.asnumpy()


def ms_nllloss_bf16_supported():
    """Check whether current backend supports bf16 for nll_loss."""
    test_x = ms.Tensor(generate_random_input((2, 4), np.float32), dtype=ms.bfloat16)
    test_target = ms.Tensor(generate_labels((2,), 4), dtype=ms.int64)
    try:
        _ = mint.nn.NLLLoss(reduction="none")(test_x, test_target)
    except TypeError:
        return False
    return True


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("reduction", ["none", "sum"])
def test_nllloss_basic(mode, reduction):
    """
    Feature: Basic nll_loss forward and backward.
    Description: Verify nll_loss forward and input gradient for reduction none and sum in pynative and KBK modes.
    Expectation: MindSpore outputs and gradients are identical to PyTorch.
    """
    _set_mode(mode)
    x_np = generate_random_input((4, 10), np.float32)
    target_np = generate_labels((4,), 10)

    expect, expect_grad = torch_forward_and_grad(x_np, target_np, reduction=reduction)
    out, out_grad = ms_forward_and_grad(x_np, target_np, reduction=reduction, mode=mode)

    allclose_nparray(expect, out, rtol=0, atol=0)
    allclose_nparray(expect_grad, out_grad, rtol=0, atol=0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("reduction", ["none", "sum"])
def test_nllloss_with_weight(mode, reduction):
    """
    Feature: Weighted nll_loss forward and backward.
    Description: Verify nll_loss forward and input gradient with class weight tensor for reduction none and sum.
    Expectation: MindSpore outputs and gradients are identical to PyTorch.
    """
    _set_mode(mode)
    x_np = generate_random_input((4, 10), np.float32)
    target_np = generate_labels((4,), 10)
    weight_np = np.abs(generate_random_input((10,), np.float32)) + 0.1

    expect, expect_grad = torch_forward_and_grad(x_np, target_np, weight_np=weight_np, reduction=reduction)
    out, out_grad = ms_forward_and_grad(x_np, target_np, weight_np=weight_np, reduction=reduction, mode=mode)

    allclose_nparray(expect, out, rtol=0, atol=0)
    allclose_nparray(expect_grad, out_grad, rtol=0, atol=0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("ignore_index", [-100, 0, 9])
def test_nllloss_ignore_index(mode, ignore_index):
    """
    Feature: Ignore-index behavior of nll_loss.
    Description: Verify nll_loss forward and input gradient with different ignore_index values
        in pynative and KBK modes.
    Expectation: MindSpore outputs and gradients are identical to PyTorch.
    """
    _set_mode(mode)
    x_np = generate_random_input((4, 10), np.float32)
    target_np = generate_labels((4,), 10)
    if ignore_index >= 0:
        target_np[0] = ignore_index

    expect, expect_grad = torch_forward_and_grad(x_np, target_np, ignore_index=ignore_index, reduction="none")
    out, out_grad = ms_forward_and_grad(x_np, target_np, ignore_index=ignore_index, reduction="none", mode=mode)

    allclose_nparray(expect, out, rtol=0, atol=0)
    allclose_nparray(expect_grad, out_grad, rtol=0, atol=0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(4, 10), (3, 10, 5), (2, 10, 4, 3)])
def test_nllloss_multi_dim(mode, shape):
    """
    Feature: Multi-dimensional nll_loss forward and backward.
    Description: Verify nll_loss forward and input gradient on 2D, 3D and 4D inputs in pynative and KBK modes.
    Expectation: MindSpore outputs and gradients are identical to PyTorch.
    """
    _set_mode(mode)
    x_np = generate_random_input(shape, np.float32)
    target_shape = (shape[0],) + shape[2:]
    target_np = generate_labels(target_shape, shape[1])

    expect, expect_grad = torch_forward_and_grad(x_np, target_np, reduction="none")
    out, out_grad = ms_forward_and_grad(x_np, target_np, reduction="none", mode=mode)

    allclose_nparray(expect, out, rtol=0, atol=0)
    allclose_nparray(expect_grad, out_grad, rtol=0, atol=0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nllloss_non_contiguous(mode):
    """
    Feature: Non-contiguous input support of nll_loss.
    Description: Verify nll_loss forward on non-contiguous tensors and backward on
        contiguous counterpart in pynative and KBK modes.
    Expectation: MindSpore outputs and gradients are identical to PyTorch.
    """
    _set_mode(mode)

    x_np = generate_random_input((2, 10, 3, 4), np.float32)
    target_np = generate_labels((2, 4, 3), 10)
    target_np_contig = generate_labels((2, 3, 4), 10)

    pt_x = torch.tensor(x_np).transpose(2, 3)
    assert not pt_x.is_contiguous()
    pt_target = torch.tensor(target_np, dtype=torch.int64)

    ms_x = mint.transpose(ms.Tensor(x_np, dtype=ms.float32), 2, 3)
    assert not ms_x.is_contiguous()
    ms_target = ms.Tensor(target_np, dtype=ms.int64)

    pt_out = torch.nn.NLLLoss(reduction="none")(pt_x, pt_target)
    if mode == "pynative":
        ms_out = nllloss_forward_func(ms_x, ms_target, reduction="none")
    else:
        ms_out = jit(nllloss_forward_func, backend="ms_backend", jit_level="O0")(ms_x, ms_target, None, -100, "none")

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)

    # PyTorch backward for nll_loss requires contiguous grad_input, so run backward on contiguous tensors.
    expect_grad = torch_forward_and_grad(x_np, target_np_contig, reduction="none")[1]
    out_grad = ms_forward_and_grad(x_np, target_np_contig, reduction="none", mode=mode)[1]
    allclose_nparray(expect_grad, out_grad, rtol=0, atol=0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nllloss_empty_tensor(mode):
    """
    Feature: Empty tensor handling of nll_loss.
    Description: Verify nll_loss forward and input gradient on empty input and target tensors in pynative and KBK modes.
    Expectation: MindSpore outputs and gradients are identical to PyTorch.
    """
    _set_mode(mode)
    x_np = generate_random_input((0, 10), np.float32)
    target_np = generate_labels((0,), 10)

    expect, expect_grad = torch_forward_and_grad(x_np, target_np, reduction="sum")
    out, out_grad = ms_forward_and_grad(x_np, target_np, reduction="sum", mode=mode)

    allclose_nparray(expect, out, rtol=0, atol=0)
    allclose_nparray(expect_grad, out_grad, rtol=0, atol=0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan])
def test_nllloss_inf_nan(mode, value):
    """
    Feature: Inf and NaN value handling of nll_loss.
    Description: Verify nll_loss forward and input gradient when input contains inf or nan values
        in pynative and KBK modes.
    Expectation: MindSpore outputs and gradients are identical to PyTorch.
    """
    _set_mode(mode)
    x_np = generate_random_input((4, 10), np.float32)
    x_np[0, 0] = value
    target_np = generate_labels((4,), 10)

    expect, expect_grad = torch_forward_and_grad(x_np, target_np, reduction="none")
    out, out_grad = ms_forward_and_grad(x_np, target_np, reduction="none", mode=mode)

    allclose_nparray(expect, out, rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, out_grad, rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.skip(reason="Current CPU backend does not support NLLLoss bf16 in PyNative and KBK modes.")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nllloss_bf16(mode):
    """
    Feature: BF16 coverage of nll_loss.
    Description: Verify nll_loss forward and input gradient on bf16 when backend support
        is available in pynative and KBK modes.
    Expectation: MindSpore outputs and gradients are identical to PyTorch after float32 cast.
    """
    _set_mode(mode)
    x_np = generate_random_input((4, 10), np.float32)
    target_np = generate_labels((4,), 10)

    expect, expect_grad = torch_forward_and_grad(x_np, target_np, dtype=torch.bfloat16)
    out, out_grad = ms_forward_and_grad(x_np, target_np, mode=mode, ms_dtype=ms.bfloat16)

    allclose_nparray(expect, out.astype(np.float32), rtol=0, atol=0)
    allclose_nparray(expect_grad, out_grad.astype(np.float32), rtol=0, atol=0)
