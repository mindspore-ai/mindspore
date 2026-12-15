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
# pylint: disable=unused-variable
"""BatchNorm1d op test case (mint.nn.BatchNorm1d)."""
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, mint, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray

np.random.seed(42)

# BatchNorm1d: input (N, C) or (N, C, L), num_features = C


def generate_random_input(shape, dtype=np.float32):
    """Generate random input data."""
    return np.random.randn(*shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate special input data."""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.inf
        x[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    """Generate gradient with all ones."""
    return np.ones(shape).astype(dtype)


def _set_ms_bn_params(ms_bn, weight_np, bias_np, running_mean_np, running_var_np):
    """Sync mint BatchNorm1d parameters from numpy."""
    if weight_np is not None and ms_bn.weight is not None:
        ops.assign(ms_bn.weight, ms.Tensor(weight_np, ms_bn.weight.dtype))
    if bias_np is not None and ms_bn.bias is not None:
        ops.assign(ms_bn.bias, ms.Tensor(bias_np, ms_bn.bias.dtype))
    if running_mean_np is not None and ms_bn.running_mean is not None:
        ops.assign(ms_bn.running_mean, ms.Tensor(running_mean_np, ms_bn.running_mean.dtype))
    if running_var_np is not None and ms_bn.running_var is not None:
        ops.assign(ms_bn.running_var, ms.Tensor(running_var_np, ms_bn.running_var.dtype))


def generate_expect_forward_output(torch_bn, x):
    """Expected forward using PyTorch BatchNorm1d."""
    return torch_bn(x)


def generate_expect_backward_output(torch_bn, x, grad):
    """Expected backward using PyTorch BatchNorm1d."""
    if x.is_leaf:
        x.requires_grad_(True)
        out = torch_bn(x)
        out.backward(grad)
        return x.grad
    x_leaf = x.detach().clone().requires_grad_(True)
    out = torch_bn(x_leaf)
    out.backward(grad)
    return x_leaf.grad


def batchnorm1d_forward_func(ms_bn, x):
    """MindSpore forward: mint.nn.BatchNorm1d."""
    return ms_bn(x)


def batchnorm1d_backward_func(ms_bn, x):
    """MindSpore backward for BatchNorm1d."""
    def fw(inp):
        return ms_bn(inp)
    return ops.grad(fw, (0,))(x)


def _make_ms_bn(num_features, eps=1e-5, momentum=0.1, training=False,
                weight_np=None, bias_np=None, running_mean_np=None, running_var_np=None):
    """Create mint.nn.BatchNorm1d and sync params."""
    ms_bn = mint.nn.BatchNorm1d(num_features=num_features, eps=eps, momentum=momentum,
                                affine=True, track_running_stats=True)
    if not training:
        ms_bn.set_train(False)
    if weight_np is not None:
        _set_ms_bn_params(ms_bn, weight_np, bias_np, running_mean_np, running_var_np)
    return ms_bn


def _make_torch_bn(num_features, eps=1e-5, momentum=0.1, training=False,
                  weight_np=None, bias_np=None, running_mean_np=None, running_var_np=None):
    """Create torch.nn.BatchNorm1d and sync params."""
    torch_bn = torch.nn.BatchNorm1d(num_features=num_features, eps=eps, momentum=momentum)
    if not training:
        torch_bn.eval()
    if weight_np is not None:
        torch_bn.weight.data = torch.tensor(weight_np, dtype=torch.float32)
        torch_bn.bias.data = torch.tensor(bias_np, dtype=torch.float32)
        torch_bn.running_mean.data = torch.tensor(running_mean_np, dtype=torch.float32)
        torch_bn.running_var.data = torch.tensor(running_var_np, dtype=torch.float32)
    return torch_bn


def batchnorm1d_forward(mode, ms_bn, x):
    """Forward wrapper for pynative / KBK."""
    if mode == "pynative":
        return ms_bn(x)
    return KBK_BATCHNORM1D_FORWARD(ms_bn, x)


def batchnorm1d_backward(mode, ms_bn, x):
    """Backward wrapper for pynative / KBK."""
    if mode == "pynative":
        def fw(inp):
            return ms_bn(inp)
        return ops.grad(fw, (0,))(x)
    return KBK_BATCHNORM1D_BACKWARD(ms_bn, x)


# Jit-wrapped forward/backward: first create a cell, then jit the call
def _batchnorm1d_forward_cell(ms_bn, x):
    return ms_bn(x)


def _batchnorm1d_backward_cell(ms_bn, x):
    def fw(inp):
        return ms_bn(inp)
    return ops.grad(fw, (0,))(x)


KBK_BATCHNORM1D_FORWARD = jit(_batchnorm1d_forward_cell, backend="ms_backend", jit_level="O0")
KBK_BATCHNORM1D_BACKWARD = jit(_batchnorm1d_backward_cell, backend="ms_backend", jit_level="O0")


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(4, 8), (4, 8, 16)])
def test_batchnorm1d_std(mode, shape):
    """
    Feature: standard forward and backward for BatchNorm1d.
    Description: test mint.nn.BatchNorm1d with (N, C) and (N, C, L).
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    num_features = shape[1]
    np.random.seed(0)
    x_np = generate_random_input(shape)
    w_np = np.random.randn(num_features).astype(np.float32)
    b_np = np.random.randn(num_features).astype(np.float32)
    rm_np = np.random.randn(num_features).astype(np.float32)
    rv_np = np.abs(np.random.randn(num_features).astype(np.float32)) + 1.0
    torch_bn = _make_torch_bn(num_features, weight_np=w_np, bias_np=b_np,
                              running_mean_np=rm_np, running_var_np=rv_np, training=False)
    ms_bn = _make_ms_bn(num_features, weight_np=w_np, bias_np=b_np,
                        running_mean_np=rm_np, running_var_np=rv_np, training=False)
    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_bn, torch_x)
    grad_np = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_bn, torch_x, torch.tensor(grad_np))
    ms_x = ms.Tensor(x_np)
    output = batchnorm1d_forward(mode, ms_bn, ms_x)
    output_grad = batchnorm1d_backward(mode, ms_bn, ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_batchnorm1d_dtype_coverage(mode):
    """
    Feature: dtype coverage for BatchNorm1d.
    Description: test mint.nn.BatchNorm1d with float32.
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (4, 8, 16)
    num_features = shape[1]
    dtype = np.float32
    np.random.seed(1)
    x_np = generate_random_input(shape, dtype)
    w_np = np.random.randn(num_features).astype(dtype)
    b_np = np.random.randn(num_features).astype(dtype)
    rm_np = np.random.randn(num_features).astype(dtype)
    rv_np = (np.abs(np.random.randn(num_features).astype(dtype)) + 1.0)
    torch_bn = _make_torch_bn(num_features, weight_np=w_np, bias_np=b_np,
                              running_mean_np=rm_np, running_var_np=rv_np, training=False)
    ms_bn = _make_ms_bn(num_features, weight_np=w_np, bias_np=b_np,
                        running_mean_np=rm_np, running_var_np=rv_np, training=False)
    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_bn, torch_x)
    ms_x = ms.Tensor(x_np)
    output = batchnorm1d_forward(mode, ms_bn, ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad_np = generate_ones_grad(expect.shape, dtype)
    expect_grad = generate_expect_backward_output(torch_bn, torch_x, torch.tensor(grad_np))
    output_grad = batchnorm1d_backward(mode, ms_bn, ms_x)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["inf", "nan", "zero", "large", "small"])
def test_batchnorm1d_special_values(mode, special_type):
    """
    Feature: special value handling for BatchNorm1d.
    Description: test with inf, nan, zero, large and small values.
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (2, 3, 8)
    num_features = shape[1]
    np.random.seed(2)
    x_np = generate_special_input(shape, np.float32, special_type)
    w_np = np.random.randn(num_features).astype(np.float32)
    b_np = np.random.randn(num_features).astype(np.float32)
    rm_np = np.random.randn(num_features).astype(np.float32)
    rv_np = np.abs(np.random.randn(num_features).astype(np.float32)) + 1.0
    torch_bn = _make_torch_bn(num_features, weight_np=w_np, bias_np=b_np,
                              running_mean_np=rm_np, running_var_np=rv_np, training=False)
    ms_bn = _make_ms_bn(num_features, weight_np=w_np, bias_np=b_np,
                        running_mean_np=rm_np, running_var_np=rv_np, training=False)
    torch_x = torch.tensor(x_np)
    expect = generate_expect_forward_output(torch_bn, torch_x)
    ms_x = ms.Tensor(x_np)
    output = batchnorm1d_forward(mode, ms_bn, ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad_np = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_bn, torch_x, torch.tensor(grad_np))
    output_grad = batchnorm1d_backward(mode, ms_bn, ms_x)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_batchnorm1d_empty_tensor(mode):
    """
    Feature: empty tensor for BatchNorm1d.
    Description: test with batch size 0.
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (0, 3, 8)
    num_features = shape[1]
    x_np = np.empty(shape, dtype=np.float32)
    w_np = np.ones(num_features, dtype=np.float32)
    b_np = np.zeros(num_features, dtype=np.float32)
    rm_np = np.zeros(num_features, dtype=np.float32)
    rv_np = np.ones(num_features, dtype=np.float32)
    torch_bn = _make_torch_bn(num_features, weight_np=w_np, bias_np=b_np,
                              running_mean_np=rm_np, running_var_np=rv_np, training=False)
    ms_bn = _make_ms_bn(num_features, weight_np=w_np, bias_np=b_np,
                        running_mean_np=rm_np, running_var_np=rv_np, training=False)
    torch_x = torch.tensor(x_np)
    expect = generate_expect_forward_output(torch_bn, torch_x)
    ms_x = ms.Tensor(x_np)
    output = batchnorm1d_forward(mode, ms_bn, ms_x)
    assert output.shape == expect.shape
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad_np = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_bn, torch_x, torch.tensor(grad_np))
    output_grad = batchnorm1d_backward(mode, ms_bn, ms_x)
    assert output_grad.shape == expect_grad.shape
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_batchnorm1d_non_contiguous(mode):
    """
    Feature: non-contiguous input for BatchNorm1d.
    Description: test with transposed input.
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (4, 8, 16)
    np.random.seed(3)
    x_np = generate_random_input(shape)
    # After transpose(0,1) input becomes (8, 4, 16) i.e. N=8, C=4, so num_features=4
    num_features = shape[0]
    w_np = np.random.randn(num_features).astype(np.float32)
    b_np = np.random.randn(num_features).astype(np.float32)
    rm_np = np.random.randn(num_features).astype(np.float32)
    rv_np = np.abs(np.random.randn(num_features).astype(np.float32)) + 1.0
    torch_bn = _make_torch_bn(num_features, weight_np=w_np, bias_np=b_np,
                              running_mean_np=rm_np, running_var_np=rv_np, training=False)
    ms_bn = _make_ms_bn(num_features, weight_np=w_np, bias_np=b_np,
                        running_mean_np=rm_np, running_var_np=rv_np, training=False)
    pt_x = torch.tensor(x_np).transpose(0, 1)
    assert not pt_x.is_contiguous()
    ms_x_base = ms.Tensor(x_np)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    expect = generate_expect_forward_output(torch_bn, pt_x)
    output = batchnorm1d_forward(mode, ms_bn, ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad_np = np.ones(expect.shape, dtype=np.float32)
    expect_grad = generate_expect_backward_output(torch_bn, pt_x, torch.tensor(grad_np))
    output_grad = batchnorm1d_backward(mode, ms_bn, ms_x)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_batchnorm1d_dynamic_shape(mode):
    """
    Feature: dynamic shape support for BatchNorm1d.
    Description:
        KBK: compile once with dynamic batch size (None, C, L), run with different N; verify forward+backward.
        pynative: run with different N in eager; verify forward+backward.
    Expectation: MindSpore matches PyTorch on CPU for each runtime shape.
    """
    np.random.seed(4)
    c, l = 8, 16
    num_features = c
    w_np = np.random.randn(num_features).astype(np.float32)
    b_np = np.random.randn(num_features).astype(np.float32)
    rm_np = np.random.randn(num_features).astype(np.float32)
    rv_np = np.abs(np.random.randn(num_features).astype(np.float32)) + 1.0
    torch_bn = _make_torch_bn(num_features, weight_np=w_np, bias_np=b_np,
                              running_mean_np=rm_np, running_var_np=rv_np, training=False)
    ms_bn = _make_ms_bn(num_features, weight_np=w_np, bias_np=b_np,
                        running_mean_np=rm_np, running_var_np=rv_np, training=False)
    if mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        def fw(x):
            return ms_bn(x)
        grad_fn = ops.grad(fw, (0,))
        fw_jit = jit(fw, backend="ms_backend", jit_level="O0",
                     input_signature=(ms.Tensor(shape=[None, c, l], dtype=ms.float32),))
        grad_jit = jit(grad_fn, backend="ms_backend", jit_level="O0",
                       input_signature=(ms.Tensor(shape=[None, c, l], dtype=ms.float32),))
    else:
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        def fw(x):
            return ms_bn(x)
        grad_fn = ops.grad(fw, (0,))
        fw_jit = fw
        grad_jit = grad_fn
    for n in [2, 5]:
        x_np = np.random.randn(n, c, l).astype(np.float32)
        ms_x = ms.Tensor(x_np)
        ms_out = fw_jit(ms_x)
        ms_grad = grad_jit(ms_x)
        pt_x = torch.tensor(x_np, requires_grad=True)
        expect = generate_expect_forward_output(torch_bn, pt_x)
        grad_np = np.ones(expect.shape, dtype=np.float32)
        expect_grad = generate_expect_backward_output(torch_bn, pt_x, torch.tensor(grad_np))
        allclose_nparray(expect.detach().numpy(), ms_out.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_batchnorm1d_vmap(mode, batch_size):
    """
    Feature: vmap support for BatchNorm1d.
    Description: test mint.nn.BatchNorm1d with vmap over batch dimension (forward and backward).
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    np.random.seed(4)
    num_features = 4
    single_shape = (2, num_features, 8)
    shape = (batch_size,) + single_shape
    x_np = generate_random_input(shape)
    w_np = np.random.randn(num_features).astype(np.float32)
    b_np = np.random.randn(num_features).astype(np.float32)
    rm_np = np.random.randn(num_features).astype(np.float32)
    rv_np = np.abs(np.random.randn(num_features).astype(np.float32)) + 1.0
    torch_bn = _make_torch_bn(num_features, weight_np=w_np, bias_np=b_np,
                              running_mean_np=rm_np, running_var_np=rv_np, training=False)
    ms_bn = _make_ms_bn(num_features, weight_np=w_np, bias_np=b_np,
                        running_mean_np=rm_np, running_var_np=rv_np, training=False)
    def ms_forward(x):
        return ms_bn(x)
    vmap_forward = vmap(ms_forward, in_axes=0)
    if mode == "KBK":
        vmap_forward = jit(vmap_forward, backend="ms_backend", jit_level="O0")
    torch_x = torch.tensor(x_np)
    expect = torch.stack([torch_bn(torch_x[i]) for i in range(batch_size)])
    ms_x = ms.Tensor(x_np)
    output = vmap_forward(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    # Backward
    grad_np = np.ones(expect.shape, dtype=np.float32)
    expect_grad = torch.stack([
        generate_expect_backward_output(torch_bn, torch_x[i], torch.tensor(grad_np[i]))
        for i in range(batch_size)
    ])
    def forward_sum(x):
        return vmap_forward(x).sum()
    grad_fn = ops.grad(forward_sum, (0,))
    if mode == "KBK":
        grad_fn = jit(grad_fn, backend="ms_backend", jit_level="O0")
    output_grad = grad_fn(ms_x)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)
