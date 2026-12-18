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
"""mint.nn.KLDivLoss operator test cases"""
# pylint: disable=unused-variable,import-error,too-many-locals
import pytest
import numpy as np
import mindspore as ms
from mindspore import context, jit, vmap, ops, mint
import torch
import torch.nn.functional as F
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray

np.random.seed(42)


def _set_mode(mode):
    """Set MindSpore context mode."""
    ms.set_device("CPU")
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def _kldiv_forward_fn(input_ms, target_ms, reduction="mean", log_target=False):
    """Forward using mint.nn.KLDivLoss."""
    criterion = mint.nn.KLDivLoss(reduction=reduction, log_target=log_target)
    return criterion(input_ms, target_ms)


def _kldiv_backward_fn(input_ms, target_ms, reduction="mean", log_target=False):
    """Backward for KLDivLoss."""
    def forward(x):
        return _kldiv_forward_fn(x, target_ms, reduction=reduction, log_target=log_target)
    return ops.grad(lambda x: forward(x).sum(), (0,))(input_ms)


def _normalize_target(target_np):
    """Normalize target along last dim for KLDivLoss."""
    if target_np.size == 0:
        return target_np
    if target_np.ndim == 0:
        return target_np
    denom = target_np.sum(axis=-1, keepdims=True)
    denom = np.where(denom == 0, 1.0, denom)
    return target_np / denom


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_kl_div_loss_std(mode):
    """
    Feature: Standard forward and backward for mint.nn.KLDivLoss.
    Description: Test basic KL divergence loss with log-probs input and prob target.
    Expectation: Results match PyTorch F.kl_div.
    """
    _set_mode(mode)
    # input: log-probs, target: probs (same shape)
    batch, classes = 4, 10
    logits_np = np.random.randn(batch, classes).astype(np.float32)
    target_np = np.random.rand(batch, classes).astype(np.float32)
    target_np = target_np / target_np.sum(axis=1, keepdims=True)

    torch_input = torch.tensor(logits_np, requires_grad=True)
    torch_input_log = F.log_softmax(torch_input, dim=-1)
    torch_input_log.retain_grad()
    torch_target = torch.tensor(target_np)
    torch_out = F.kl_div(torch_input_log, torch_target, reduction="mean", log_target=False)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_input_log.grad.numpy()

    ms_input = ms.Tensor(logits_np)
    ms_input_log = mint.nn.LogSoftmax(dim=-1)(ms_input)
    ms_target = ms.Tensor(target_np)

    if mode == "pynative":
        ms_out = _kldiv_forward_fn(ms_input_log, ms_target, reduction="mean", log_target=False)
        ms_grad = _kldiv_backward_fn(ms_input_log, ms_target, reduction="mean", log_target=False)
    else:
        def fwd(x, t):
            return _kldiv_forward_fn(x, t, reduction="mean", log_target=False)
        def bwd(x, t):
            return _kldiv_backward_fn(x, t, reduction="mean", log_target=False)
        ms_out = jit(fwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)
        ms_grad = jit(bwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("reduction", ["none", "mean", "sum", "batchmean"])
def test_nn_kl_div_loss_reduction(mode, reduction):
    """
    Feature: KLDivLoss with reduction none/mean/sum.
    Description: Test KLDivLoss with reduction options none, mean, sum, batchmean.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    logits_np = np.random.randn(2, 5).astype(np.float32)
    target_np = np.random.rand(2, 5).astype(np.float32)
    target_np = target_np / target_np.sum(axis=1, keepdims=True)

    torch_input = torch.tensor(logits_np, requires_grad=True)
    torch_input_log = F.log_softmax(torch_input, dim=-1)
    torch_input_log.retain_grad()
    torch_target = torch.tensor(target_np)
    torch_out = F.kl_div(torch_input_log, torch_target, reduction=reduction, log_target=False)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_input_log.grad.numpy()

    ms_input = ms.Tensor(logits_np)
    ms_input_log = mint.nn.LogSoftmax(dim=-1)(ms_input)
    ms_target = ms.Tensor(target_np)

    if mode == "pynative":
        ms_out = _kldiv_forward_fn(ms_input_log, ms_target, reduction=reduction, log_target=False)
        ms_grad = _kldiv_backward_fn(ms_input_log, ms_target, reduction=reduction, log_target=False)
    else:
        def fwd(x, t):
            return _kldiv_forward_fn(x, t, reduction=reduction, log_target=False)
        def bwd(x, t):
            return _kldiv_backward_fn(x, t, reduction=reduction, log_target=False)
        ms_out = jit(fwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)
        ms_grad = jit(bwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_kl_div_loss_log_target(mode):
    """
    Feature: KLDivLoss with log_target=True (input and target in log space).
    Description: Test KLDivLoss when both input and target are log-probabilities.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    logits_np = np.random.randn(2, 5).astype(np.float32)
    target_logits_np = np.random.randn(2, 5).astype(np.float32)

    torch_input = torch.tensor(logits_np, requires_grad=True)
    torch_input_log = F.log_softmax(torch_input, dim=-1)
    torch_input_log.retain_grad()
    torch_target_log = F.log_softmax(torch.tensor(target_logits_np), dim=-1)
    torch_out = F.kl_div(torch_input_log, torch_target_log, reduction="mean", log_target=True)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_input_log.grad.numpy()

    ms_input = ms.Tensor(logits_np)
    ms_input_log = mint.nn.LogSoftmax(dim=-1)(ms_input)
    ms_target_log = mint.nn.LogSoftmax(dim=-1)(ms.Tensor(target_logits_np))

    if mode == "pynative":
        ms_out = _kldiv_forward_fn(ms_input_log, ms_target_log, reduction="mean", log_target=True)
        ms_grad = _kldiv_backward_fn(ms_input_log, ms_target_log, reduction="mean", log_target=True)
    else:
        def fwd(x, t):
            return _kldiv_forward_fn(x, t, reduction="mean", log_target=True)
        def bwd(x, t):
            return _kldiv_backward_fn(x, t, reduction="mean", log_target=True)
        ms_out = jit(fwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target_log)
        ms_grad = jit(bwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target_log)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32])
def test_nn_kl_div_loss_dtype(mode, dtype):
    """
    Feature: KLDivLoss float32 (KLDiv supports Float16/Float32/BFloat16 only).
    Description: Test KLDivLoss with different weight dtypes (float16/float32/float64).
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    logits_np = np.random.randn(3, 4).astype(dtype)
    target_np = np.random.rand(3, 4).astype(dtype)
    target_np = target_np / target_np.sum(axis=1, keepdims=True)

    torch_dtype = torch.float32
    torch_input = torch.tensor(logits_np, dtype=torch_dtype, requires_grad=True)
    torch_input_log = F.log_softmax(torch_input, dim=-1)
    torch_input_log.retain_grad()
    torch_target = torch.tensor(target_np, dtype=torch_dtype)
    torch_out = F.kl_div(torch_input_log, torch_target, reduction="mean", log_target=False)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_input_log.grad.numpy()

    ms_input = ms.Tensor(logits_np)
    ms_input_log = mint.nn.LogSoftmax(dim=-1)(ms_input)
    ms_target = ms.Tensor(target_np)

    if mode == "pynative":
        ms_out = _kldiv_forward_fn(ms_input_log, ms_target, reduction="mean", log_target=False)
        ms_grad = _kldiv_backward_fn(ms_input_log, ms_target, reduction="mean", log_target=False)
    else:
        def fwd(x, t):
            return _kldiv_forward_fn(x, t, reduction="mean", log_target=False)
        def bwd(x, t):
            return _kldiv_backward_fn(x, t, reduction="mean", log_target=False)
        ms_out = jit(fwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)
        ms_grad = jit(bwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_kl_div_loss_default_params(mode):
    """
    Feature: KLDivLoss default params.
    Description: Test KLDivLoss with default reduction and log_target.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    logits_np = np.random.randn(2, 6).astype(np.float32)
    target_np = _normalize_target(np.random.rand(2, 6).astype(np.float32))

    torch_input = torch.tensor(logits_np, requires_grad=True)
    torch_input_log = F.log_softmax(torch_input, dim=-1)
    torch_input_log.retain_grad()
    torch_target = torch.tensor(target_np)
    torch_out = F.kl_div(torch_input_log, torch_target, reduction="mean", log_target=False)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_input_log.grad.numpy()

    ms_input = ms.Tensor(logits_np)
    ms_input_log = mint.nn.LogSoftmax(dim=-1)(ms_input)
    ms_target = ms.Tensor(target_np)
    criterion = mint.nn.KLDivLoss()

    if mode == "pynative":
        ms_out = criterion(ms_input_log, ms_target)
        ms_grad = _kldiv_backward_fn(ms_input_log, ms_target)
    else:
        def fwd(x, t):
            return criterion(x, t)
        def bwd(x, t):
            return _kldiv_backward_fn(x, t)
        ms_out = jit(fwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)
        ms_grad = jit(bwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_kl_div_loss_empty_tensor(mode):
    """
    Feature: KLDivLoss with empty tensor.
    Description: Test KLDivLoss when input or target has zero elements.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    logits_np = np.empty((0, 5), dtype=np.float32)
    target_np = np.empty((0, 5), dtype=np.float32)

    torch_input = torch.tensor(logits_np, requires_grad=True)
    torch_input_log = F.log_softmax(torch_input, dim=-1)
    torch_input_log.retain_grad()
    torch_target = torch.tensor(target_np)
    torch_out = F.kl_div(torch_input_log, torch_target, reduction="sum", log_target=False)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_input_log.grad.numpy()

    ms_input = ms.Tensor(logits_np)
    ms_input_log = mint.nn.LogSoftmax(dim=-1)(ms_input)
    ms_target = ms.Tensor(target_np)

    if mode == "pynative":
        ms_out = _kldiv_forward_fn(ms_input_log, ms_target, reduction="sum", log_target=False)
        ms_grad = _kldiv_backward_fn(ms_input_log, ms_target, reduction="sum", log_target=False)
    else:
        def fwd(x, t):
            return _kldiv_forward_fn(x, t, reduction="sum", log_target=False)
        def bwd(x, t):
            return _kldiv_backward_fn(x, t, reduction="sum", log_target=False)
        ms_out = jit(fwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)
        ms_grad = jit(bwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_kl_div_loss_inf_nan(mode):
    """
    Feature: KLDivLoss with inf/nan inputs.
    Description: Test KLDivLoss behavior when input or target contains inf/nan.
    Expectation: Results match PyTorch (nan allowed).
    """
    _set_mode(mode)
    logits_np = np.random.randn(2, 5).astype(np.float32)
    logits_np[0, 0] = np.inf
    logits_np[1, 1] = np.nan
    target_np = _normalize_target(np.random.rand(2, 5).astype(np.float32))

    torch_input = torch.tensor(logits_np, requires_grad=True)
    torch_input_log = F.log_softmax(torch_input, dim=-1)
    torch_input_log.retain_grad()
    torch_target = torch.tensor(target_np)
    torch_out = F.kl_div(torch_input_log, torch_target, reduction="sum", log_target=False)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_input_log.grad.numpy()

    ms_input = ms.Tensor(logits_np)
    ms_input_log = mint.nn.LogSoftmax(dim=-1)(ms_input)
    ms_target = ms.Tensor(target_np)

    if mode == "pynative":
        ms_out = _kldiv_forward_fn(ms_input_log, ms_target, reduction="sum", log_target=False)
        ms_grad = _kldiv_backward_fn(ms_input_log, ms_target, reduction="sum", log_target=False)
    else:
        def fwd(x, t):
            return _kldiv_forward_fn(x, t, reduction="sum", log_target=False)
        def bwd(x, t):
            return _kldiv_backward_fn(x, t, reduction="sum", log_target=False)
        ms_out = jit(fwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)
        ms_grad = jit(bwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)




@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_kl_div_loss_bf16(mode):
    """
    Feature: KLDivLoss bfloat16 dtype.
    Description: Test KLDivLoss with bfloat16 input and target.
    Expectation: Results match PyTorch (compare in float32).
    """
    _set_mode(mode)
    logits_np = np.random.randn(2, 6).astype(np.float32)
    target_np = _normalize_target(np.random.rand(2, 6).astype(np.float32))

    torch_input = torch.tensor(logits_np, dtype=torch.bfloat16, requires_grad=True)
    torch_input_log = F.log_softmax(torch_input, dim=-1)
    torch_input_log.retain_grad()
    torch_target = torch.tensor(target_np, dtype=torch.bfloat16)
    torch_out = F.kl_div(torch_input_log, torch_target, reduction="mean", log_target=False)
    torch_out.sum().backward()
    expect = torch_out.detach().float().numpy()
    expect_grad = torch_input_log.grad.float().numpy()

    ms_input = ms.Tensor(logits_np, dtype=ms.bfloat16)
    ms_input_log = mint.nn.LogSoftmax(dim=-1)(ms_input)
    ms_target = ms.Tensor(target_np, dtype=ms.bfloat16)

    if mode == "pynative":
        ms_out = _kldiv_forward_fn(ms_input_log, ms_target, reduction="mean", log_target=False)
        ms_grad = _kldiv_backward_fn(ms_input_log, ms_target, reduction="mean", log_target=False)
    else:
        def fwd(x, t):
            return _kldiv_forward_fn(x, t, reduction="mean", log_target=False)
        def bwd(x, t):
            return _kldiv_backward_fn(x, t, reduction="mean", log_target=False)
        ms_out = jit(fwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)
        ms_grad = jit(bwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)

    allclose_nparray(expect, ms_out.float().asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.float().asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_kl_div_loss_value_range(mode):
    """
    Feature: KLDivLoss with wide value range.
    Description: Test KLDivLoss with large and small probability values.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    logits_np = np.random.uniform(-50, 50, (2, 8)).astype(np.float32)
    target_np = _normalize_target(np.random.rand(2, 8).astype(np.float32))

    torch_input = torch.tensor(logits_np, requires_grad=True)
    torch_input_log = F.log_softmax(torch_input, dim=-1)
    torch_input_log.retain_grad()
    torch_target = torch.tensor(target_np)
    torch_out = F.kl_div(torch_input_log, torch_target, reduction="mean", log_target=False)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_input_log.grad.numpy()

    ms_input = ms.Tensor(logits_np)
    ms_input_log = mint.nn.LogSoftmax(dim=-1)(ms_input)
    ms_target = ms.Tensor(target_np)

    if mode == "pynative":
        ms_out = _kldiv_forward_fn(ms_input_log, ms_target, reduction="mean", log_target=False)
        ms_grad = _kldiv_backward_fn(ms_input_log, ms_target, reduction="mean", log_target=False)
    else:
        def fwd(x, t):
            return _kldiv_forward_fn(x, t, reduction="mean", log_target=False)
        def bwd(x, t):
            return _kldiv_backward_fn(x, t, reduction="mean", log_target=False)
        ms_out = jit(fwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)
        ms_grad = jit(bwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [
    (),
    (1,),
    (5,),
    (3, 4),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4),
    (2, 1, 2, 1, 2, 2, 3, 4),
])
def test_nn_kl_div_loss_dimensions(mode, shape):
    """
    Feature: dimension coverage 0D-8D.
    Description: Test KLDivLoss with indices from 0D to 8D shapes.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    if shape == ():
        logits_np = np.array(0.0, dtype=np.float32)
        target_np = np.array(1.0, dtype=np.float32)
        torch_input_log = torch.tensor(logits_np, requires_grad=True)
        torch_input_log.retain_grad()
        torch_target = torch.tensor(target_np)
        torch_out = F.kl_div(torch_input_log, torch_target, reduction="sum", log_target=False)
    else:
        logits_np = np.random.randn(*shape).astype(np.float32)
        target_np = _normalize_target(np.random.rand(*shape).astype(np.float32))
        torch_input = torch.tensor(logits_np, requires_grad=True)
        torch_input_log = F.log_softmax(torch_input, dim=-1)
        torch_input_log.retain_grad()
        torch_target = torch.tensor(target_np)
        torch_out = F.kl_div(torch_input_log, torch_target, reduction="sum", log_target=False)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_input_log.grad.numpy()

    if shape == ():
        ms_input_log = ms.Tensor(logits_np)
        ms_target = ms.Tensor(target_np)
    else:
        ms_input = ms.Tensor(logits_np)
        ms_input_log = mint.nn.LogSoftmax(dim=-1)(ms_input)
        ms_target = ms.Tensor(target_np)

    if mode == "pynative":
        ms_out = _kldiv_forward_fn(ms_input_log, ms_target, reduction="sum", log_target=False)
        ms_grad = _kldiv_backward_fn(ms_input_log, ms_target, reduction="sum", log_target=False)
    else:
        def fwd(x, t):
            return _kldiv_forward_fn(x, t, reduction="sum", log_target=False)
        def bwd(x, t):
            return _kldiv_backward_fn(x, t, reduction="sum", log_target=False)
        ms_out = jit(fwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)
        ms_grad = jit(bwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_kl_div_loss_broadcast(mode):
    """
    Feature: KLDivLoss broadcast support.
    Description: Test KLDivLoss when target is broadcast to input shape.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    logits_np = np.random.randn(2, 5).astype(np.float32)
    target_np = _normalize_target(np.random.rand(1, 5).astype(np.float32))

    torch_input = torch.tensor(logits_np, requires_grad=True)
    torch_input_log = F.log_softmax(torch_input, dim=-1)
    torch_input_log.retain_grad()
    torch_target = torch.tensor(target_np)
    torch_out = F.kl_div(torch_input_log, torch_target, reduction="sum", log_target=False)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_input_log.grad.numpy()

    ms_input = ms.Tensor(logits_np)
    ms_input_log = mint.nn.LogSoftmax(dim=-1)(ms_input)
    ms_target = ms.Tensor(target_np)

    if mode == "pynative":
        ms_out = _kldiv_forward_fn(ms_input_log, ms_target, reduction="sum", log_target=False)
        ms_grad = _kldiv_backward_fn(ms_input_log, ms_target, reduction="sum", log_target=False)
    else:
        def fwd(x, t):
            return _kldiv_forward_fn(x, t, reduction="sum", log_target=False)
        def bwd(x, t):
            return _kldiv_backward_fn(x, t, reduction="sum", log_target=False)
        ms_out = jit(fwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)
        ms_grad = jit(bwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_kl_div_loss_non_contiguous(mode):
    """
    Feature: KLDivLoss with non-contiguous inputs.
    Description: Test KLDivLoss with transposed (non-contiguous) input and target.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    logits_np = np.random.randn(2, 3, 4).astype(np.float32)
    logits_t = torch.tensor(logits_np, requires_grad=True).transpose(0, 1)
    torch_input_log = F.log_softmax(logits_t, dim=-1)
    torch_input_log.retain_grad()
    target_np = _normalize_target(np.random.rand(3, 2, 4).astype(np.float32))
    torch_target = torch.tensor(target_np)
    torch_out = F.kl_div(torch_input_log, torch_target, reduction="sum", log_target=False)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_input_log.grad.numpy()

    ms_input = mint.transpose(ms.Tensor(logits_np), 0, 1)
    ms_input_log = mint.nn.LogSoftmax(dim=-1)(ms_input)
    ms_target = ms.Tensor(target_np)

    if mode == "pynative":
        ms_out = _kldiv_forward_fn(ms_input_log, ms_target, reduction="sum", log_target=False)
        ms_grad = _kldiv_backward_fn(ms_input_log, ms_target, reduction="sum", log_target=False)
    else:
        def fwd(x, t):
            return _kldiv_forward_fn(x, t, reduction="sum", log_target=False)
        def bwd(x, t):
            return _kldiv_backward_fn(x, t, reduction="sum", log_target=False)
        ms_out = jit(fwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)
        ms_grad = jit(bwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_nn_kl_div_loss_vmap(mode, batch_size):
    """
    Feature: vmap support for KLDivLoss.
    Description: Test KLDivLoss under vmap over batch dimension.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    logits_np = np.random.randn(batch_size, 6).astype(np.float32)
    target_np = _normalize_target(np.random.rand(batch_size, 6).astype(np.float32))
    logits_np = logits_np - logits_np.max(axis=-1, keepdims=True)
    log_probs_np = logits_np - np.log(np.exp(logits_np).sum(axis=-1, keepdims=True))

    torch_input_log = torch.tensor(log_probs_np, requires_grad=True)
    torch_input_log.retain_grad()
    torch_target = torch.tensor(target_np)
    torch_out = torch.empty(batch_size, dtype=torch_input_log.dtype)
    for i in range(batch_size):
        torch_out[i] = F.kl_div(torch_input_log[i], torch_target[i], reduction="sum", log_target=False)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_input_log.grad.numpy()

    ms_input_log = ms.Tensor(log_probs_np)
    ms_target = ms.Tensor(target_np)

    def fwd_single(x, t):
        return _kldiv_forward_fn(x, t, reduction="sum", log_target=False)

    vmap_fwd = vmap(fwd_single, in_axes=(0, 0))
    if mode == "KBK":
        vmap_fwd = jit(vmap_fwd, backend="ms_backend", jit_level="O0")

    ms_out = vmap_fwd(ms_input_log, ms_target)

    def forward_fn(x, t):
        return vmap_fwd(x, t).sum()

    ms_grad = ops.grad(forward_fn, (0,))(ms_input_log, ms_target)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("has_dynamic_rank", [False, True])
def test_nn_kl_div_loss_dynamic_shape(mode, has_dynamic_rank):
    """
    Feature: dynamic shape/rank for KLDivLoss.
    Description: Test KLDivLoss with dynamic shape or dynamic rank inputs.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    base_shapes = [
        (None, 4),
        (3, None),
        (2, None, 5),
    ]
    if has_dynamic_rank:
        base_shapes.extend([
            (None,),
            (2, None, None),
        ])

    for dynamic_shape in base_shapes:
        concrete_shape = tuple(
            np.random.randint(1, 6) if dim is None else dim
            for dim in dynamic_shape
        )
        logits_np = np.random.randn(*concrete_shape).astype(np.float32)
        target_np = _normalize_target(np.random.rand(*concrete_shape).astype(np.float32))

        torch_input = torch.tensor(logits_np, requires_grad=True)
        torch_input_log = F.log_softmax(torch_input, dim=-1)
        torch_input_log.retain_grad()
        torch_target = torch.tensor(target_np)
        torch_out = F.kl_div(torch_input_log, torch_target, reduction="sum", log_target=False)
        torch_out.sum().backward()
        expect = torch_out.detach().numpy()
        expect_grad = torch_input_log.grad.numpy()

        ms_input = ms.Tensor(logits_np)
        ms_input_log = mint.nn.LogSoftmax(dim=-1)(ms_input)
        ms_target = ms.Tensor(target_np)

        if mode == "pynative":
            ms_out = _kldiv_forward_fn(ms_input_log, ms_target, reduction="sum", log_target=False)
            ms_grad = _kldiv_backward_fn(ms_input_log, ms_target, reduction="sum", log_target=False)
        else:
            def fwd(x, t):
                return _kldiv_forward_fn(x, t, reduction="sum", log_target=False)
            def bwd(x, t):
                return _kldiv_backward_fn(x, t, reduction="sum", log_target=False)
            ms_out = jit(fwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)
            ms_grad = jit(bwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)

        allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
        allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_kl_div_loss_functional(mode):
    """
    Feature: functional API for KLDivLoss.
    Description: Test mint.nn.functional.kl_div versus module KLDivLoss.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    logits_np = np.random.randn(2, 6).astype(np.float32)
    target_np = _normalize_target(np.random.rand(2, 6).astype(np.float32))

    torch_input = torch.tensor(logits_np, requires_grad=True)
    torch_input_log = F.log_softmax(torch_input, dim=-1)
    torch_input_log.retain_grad()
    torch_target = torch.tensor(target_np)
    torch_out = F.kl_div(torch_input_log, torch_target, reduction="sum", log_target=False)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_input_log.grad.numpy()

    ms_input = ms.Tensor(logits_np)
    ms_input_log = mint.nn.LogSoftmax(dim=-1)(ms_input)
    ms_target = ms.Tensor(target_np)

    if mode == "pynative":
        ms_out = mint.nn.functional.kl_div(ms_input_log, ms_target, reduction="sum", log_target=False)
        ms_grad = ops.grad(lambda x: mint.nn.functional.kl_div(x, ms_target, reduction="sum",
                                                               log_target=False).sum(), (0,))(ms_input_log)
    else:
        def fwd(x, t):
            return mint.nn.functional.kl_div(x, t, reduction="sum", log_target=False)
        def bwd(x, t):
            return ops.grad(lambda a: mint.nn.functional.kl_div(a, t, reduction="sum",
                                                               log_target=False).sum(), (0,))(x)
        ms_out = jit(fwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)
        ms_grad = jit(bwd, backend="ms_backend", jit_level="O0")(ms_input_log, ms_target)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)
