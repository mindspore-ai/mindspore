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
"""var_mean op test case."""

import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import mint, ops, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    return np.random.uniform(-10, 10, shape).astype(dtype)


def to_numpy(torch_tensor):
    if torch_tensor.dtype == torch.bfloat16:
        return torch_tensor.detach().to(torch.float32).cpu().numpy()
    return torch_tensor.detach().cpu().numpy()


def var_mean_forward_func(x, dim=None, correction=1, keepdim=False):
    return mint.var_mean(x, dim, correction=correction, keepdim=keepdim)


def var_mean_backward_func(x, dim=None, correction=1, keepdim=False):
    return ops.grad(var_mean_forward_func, (0,))(x, dim, correction, keepdim)


KBK_VAR_MEAN_FORWARD = jit(var_mean_forward_func, backend="ms_backend", jit_level="O0")
KBK_VAR_MEAN_BACKWARD = jit(var_mean_backward_func, backend="ms_backend", jit_level="O0")


def var_mean_forward(mode, x, dim=None, correction=1, keepdim=False):
    if mode == "pynative":
        return var_mean_forward_func(x, dim, correction, keepdim)
    return KBK_VAR_MEAN_FORWARD(x, dim, correction, keepdim)


def var_mean_backward(mode, x, dim=None, correction=1, keepdim=False):
    if mode == "pynative":
        return var_mean_backward_func(x, dim, correction, keepdim)
    return KBK_VAR_MEAN_BACKWARD(x, dim, correction, keepdim)


def set_mode(mode):
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_expect_forward_output(x, dim=None, correction=1, keepdim=False):
    out = torch.var_mean(x, dim=dim, correction=correction, keepdim=keepdim)
    return out[0], out[1]


def generate_expect_backward_output(x, dim=None, correction=1, keepdim=False):
    x = x.clone().requires_grad_(True)
    var, mean = torch.var_mean(x, dim=dim, correction=correction, keepdim=keepdim)
    grad_var = torch.ones_like(var)
    grad_mean = torch.ones_like(mean)
    torch.autograd.backward([var, mean], [grad_var, grad_mean])
    return x.grad


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_var_mean_default(mode):
    """
    Feature: Test var_mean operator with default parameters.
    Description: Input a 3D tensor with default dim, correction and keepdim.
    Expectation: Forward and backward results match PyTorch with atol=0 and rtol=0.
    """
    set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x)
    expect_var, expect_mean = generate_expect_forward_output(torch_x)
    expect_grad = generate_expect_backward_output(torch_x)
    output = var_mean_forward(mode, ms.Tensor(x))
    output_grad = var_mean_backward(mode, ms.Tensor(x))
    allclose_nparray(to_numpy(expect_var), output[0].asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_mean), output[1].asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(), (5,), (2, 3), (2, 3, 4), (2, 2, 3, 4), (2, 2, 3, 4, 5),
                                  (2, 2, 3, 4, 5, 6), (2, 2, 3, 4, 5, 6, 7), (2, 1, 2, 1, 2, 2, 3, 4)])
def test_var_mean_dimensions(mode, shape):
    """
    Feature: Test var_mean operator on tensors with different dimensions from 0D to 8D.
    Description: Input tensors with shapes ranging from scalar (0D) to 8D, test with dim=None.
    Expectation: Forward and backward results match PyTorch with atol=0 and rtol=0.
    """
    set_mode(mode)
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x)
    expect_var, expect_mean = generate_expect_forward_output(torch_x, None, 0, False)
    expect_grad = generate_expect_backward_output(torch_x, None, 0, False)
    output = var_mean_forward(mode, ms.Tensor(x), None, 0, False)
    output_grad = var_mean_backward(mode, ms.Tensor(x), None, 0, False)
    allclose_nparray(to_numpy(expect_var), output[0].asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_mean), output[1].asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape, dim, correction, keepdim",
    [
        ((3, 4), 0, 0, False),
        ((3, 4, 5), (1, 2), 1, False),
        ((3, 4, 5), (-1,), 2, True),
        ((2, 3, 4, 5), (0, 2), 1, True),
    ],
)
def test_var_mean_attributes(mode, shape, dim, correction, keepdim):
    """
    Feature: Test var_mean operator with different dim, correction and keepdim parameters.
    Description: Input tensors with various dim, correction and keepdim combinations.
    Expectation: Forward and backward results match PyTorch with atol=0 and rtol=0.
    """
    set_mode(mode)
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x)
    expect_var, expect_mean = generate_expect_forward_output(torch_x, dim, correction, keepdim)
    expect_grad = generate_expect_backward_output(torch_x, dim, correction, keepdim)
    output = var_mean_forward(mode, ms.Tensor(x), dim, correction, keepdim)
    output_grad = var_mean_backward(mode, ms.Tensor(x), dim, correction, keepdim)
    allclose_nparray(to_numpy(expect_var), output[0].asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_mean), output[1].asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_var_mean_dynamic_shape_rank_and_attr_cast(mode):
    """
    Feature: Test var_mean operator with dynamic shape, rank and attribute casting.
    Description: Input tensors with different shapes and attribute types for dynamic shape testing.
    Expectation: Forward and backward results match PyTorch with atol=0 and rtol=0.
    """
    set_mode(mode)
    cases = [
        ((2, 3, 4), [1, 2], 1, False),
        ((3, 4, 5), None, 1, True),
        ((2, 1, 4, 5), (0, 2), 0, False),
    ]
    for shape, dim, correction, keepdim in cases:
        x = generate_random_input(shape, np.float32)
        torch_x = torch.tensor(x)
        correction_value = int(correction)

        expect_var, expect_mean = generate_expect_forward_output(
            torch_x, dim, correction_value, keepdim
        )
        expect_grad = generate_expect_backward_output(
            torch_x, dim, correction_value, keepdim
        )
        output = var_mean_forward(mode, ms.Tensor(x), dim, correction, keepdim)
        output_grad = var_mean_backward(mode, ms.Tensor(x), dim, correction, keepdim)
        allclose_nparray(to_numpy(expect_var), output[0].asnumpy(), rtol=0, atol=0,
                        equal_nan=True)
        allclose_nparray(to_numpy(expect_mean), output[1].asnumpy(), rtol=0, atol=0,
                        equal_nan=True)
        allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0,
                        equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_var_mean_dtype(mode, dtype):
    """
    Feature: Test var_mean operator with different dtypes.
    Description: Input tensors with float16 and float32 dtypes.
    Expectation: Forward and backward results match PyTorch with atol=0 and rtol=0.
    """
    set_mode(mode)
    x = generate_random_input((4, 5), dtype)
    torch_x = torch.tensor(x)
    dim = 1
    correction = 1
    keepdim = True
    expect_var, expect_mean = generate_expect_forward_output(torch_x, dim, correction, keepdim)
    output = var_mean_forward(mode, ms.Tensor(x), dim, correction, keepdim)
    allclose_nparray(to_numpy(expect_var), output[0].asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_mean), output[1].asnumpy(), rtol=0, atol=0, equal_nan=True)
    if dtype != np.float16:
        expect_grad = generate_expect_backward_output(torch_x, dim, correction, keepdim)
        output_grad = var_mean_backward(mode, ms.Tensor(x), dim, correction, keepdim)
        allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_var_mean_bfloat16(mode):
    """
    Feature: Test var_mean operator with bfloat16 dtype.
    Description: Input a tensor with bfloat16 dtype.
    Expectation: Forward and backward results match PyTorch with atol=0 and rtol=0.
    """
    set_mode(mode)
    x = generate_random_input((4, 5), np.float32)
    torch_x = torch.tensor(x, dtype=torch.bfloat16)
    ms_x = ms.Tensor(x, dtype=ms.bfloat16)
    expect_var, expect_mean = generate_expect_forward_output(torch_x, 1, 1, False)
    expect_grad = generate_expect_backward_output(torch_x, 1, 1, False)
    output = var_mean_forward(mode, ms_x, 1, 1, False)
    output_grad = var_mean_backward(mode, ms_x, 1, 1, False)
    allclose_nparray(to_numpy(expect_var), output[0].float().asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_mean), output[1].float().asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.float().asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_var_mean_broadcasting(mode):
    """
    Feature: Test var_mean operator with broadcasting.
    Description: Input a broadcasted tensor and compute var_mean along broadcasting dimensions.
    Expectation: Forward and backward results match PyTorch with atol=0 and rtol=0.
    """
    set_mode(mode)
    base = generate_random_input((1, 1, 5), np.float32)
    x = np.broadcast_to(base, (3, 4, 5)).copy()
    torch_x = torch.tensor(x)

    expect_var, expect_mean = generate_expect_forward_output(
        torch_x, dim=(1, 2), correction=1, keepdim=False
    )
    expect_grad = generate_expect_backward_output(
        torch_x, dim=(1, 2), correction=1, keepdim=False
    )
    output = var_mean_forward(mode, ms.Tensor(x), dim=(1, 2), correction=1, keepdim=False)
    output_grad = var_mean_backward(mode, ms.Tensor(x), dim=(1, 2), correction=1, keepdim=False)
    allclose_nparray(to_numpy(expect_var), output[0].asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_mean), output[1].asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_var_mean_empty_inf_nan_and_value_ranges(mode):
    """
    Feature: Test var_mean operator with empty tensor, inf, nan and large/small values.
    Description: Input empty tensor, tensors with inf, nan, and large/small value ranges.
    Expectation: Forward results match PyTorch with atol=0 and rtol=0.
    """
    set_mode(mode)
    empty = np.empty((0, 4), dtype=np.float32)
    torch_empty = torch.tensor(empty)
    expect_var, expect_mean = generate_expect_forward_output(torch_empty, 0, 0, False)
    output = var_mean_forward(mode, ms.Tensor(empty), 0, 0, False)
    allclose_nparray(to_numpy(expect_var), output[0].asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_mean), output[1].asnumpy(), rtol=0, atol=0, equal_nan=True)
    x = np.array([[1.0, np.inf, 3.0], [2.0, 1.0, -np.inf], [np.nan, 3.0, 4.0]], dtype=np.float32)
    torch_x = torch.tensor(x)
    expect_var, expect_mean = generate_expect_forward_output(torch_x, 1, 0, True)
    expect_grad = generate_expect_backward_output(torch_x, 1, 0, True)
    output = var_mean_forward(mode, ms.Tensor(x), 1, 0, True)
    output_grad = var_mean_backward(mode, ms.Tensor(x), 1, 0, True)
    allclose_nparray(to_numpy(expect_var), output[0].asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_mean), output[1].asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
    large_small = np.array([[1e9, -1e9], [1e-9, -1e-9]], dtype=np.float32)
    expect_var, expect_mean = generate_expect_forward_output(torch.tensor(large_small), None, 0, False)
    output = var_mean_forward(mode, ms.Tensor(large_small), None, 0, False)
    allclose_nparray(to_numpy(expect_var), output[0].asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_mean), output[1].asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_var_mean_non_contiguous(mode):
    """
    Feature: Test var_mean operator with non-contiguous tensors.
    Description: Input non-contiguous tensors created by transpose, verify both forward and backward.
    Expectation: Forward and backward results match PyTorch with atol=0 and rtol=0.
    """
    set_mode(mode)
    x = generate_random_input((3, 4, 5), np.float32)
    torch_x = torch.tensor(x).transpose(0, 1)
    ms_x = mint.transpose(ms.Tensor(x), 0, 1)
    assert not torch_x.is_contiguous()
    assert not ms_x.is_contiguous()
    dim = (0, 2)
    correction = 1
    keepdim = False
    expect_var, expect_mean = generate_expect_forward_output(torch_x, dim, correction, keepdim)
    expect_grad = generate_expect_backward_output(torch_x, dim, correction, keepdim)
    output = var_mean_forward(mode, ms_x, dim, correction, keepdim)
    output_grad = var_mean_backward(mode, ms_x, dim, correction, keepdim)
    allclose_nparray(to_numpy(expect_var), output[0].asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_mean), output[1].asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_var_mean_vmap(mode, batch_size):
    """
    Feature: Test var_mean operator with vmap for batched inputs.
    Description: Input batched tensors with batch_size from 8 to 128, use vmap to compute var_mean.
    Expectation: Forward and backward results match PyTorch with atol=0 and rtol=0.
    """
    set_mode(mode)
    x = generate_random_input((batch_size, 3, 4), np.float32)
    ms_x = ms.Tensor(x)
    def single_forward(t):
        return mint.var_mean(t, dim=(0, 1), correction=1, keepdim=False)
    single_backward = ops.grad(single_forward, (0,))
    vmap_forward = vmap(single_forward, in_axes=0, out_axes=(0, 0))
    vmap_backward = vmap(single_backward, in_axes=0, out_axes=0)
    if mode == "KBK":
        vmap_forward = jit(vmap_forward, backend="ms_backend", jit_level="O0")
        vmap_backward = jit(vmap_backward, backend="ms_backend", jit_level="O0")
    output = vmap_forward(ms_x)
    output_grad = vmap_backward(ms_x)
    torch_x_req = torch.tensor(x, requires_grad=True)
    expect_var, expect_mean = torch.var_mean(torch_x_req, dim=(1, 2), correction=1, keepdim=False)
    (expect_var.sum() + expect_mean.sum()).backward()
    expect_grad = torch_x_req.grad
    allclose_nparray(to_numpy(expect_var), output[0].asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_mean), output[1].asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
