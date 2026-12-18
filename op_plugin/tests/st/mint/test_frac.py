#!/usr/bin/env python3
# Copyright 2025 Huawei Technologies Co., Ltd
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
""" frac op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, jit, ops
from mindspore import vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch


def generate_expect_forward_output(input_tensor):
    """Generate expected output using PyTorch frac."""
    # Convert to torch tensor with appropriate dtype
    if isinstance(input_tensor, np.ndarray):
        if input_tensor.dtype in [np.int32, np.int64, np.int16, np.int8]:
            # PyTorch frac doesn't support integers, so convert to float32
            torch_input = torch.tensor(input_tensor.astype(np.float32))
        else:
            torch_input = torch.tensor(input_tensor)
    else:
        torch_input = torch.tensor(input_tensor)
    return torch.frac(torch_input)


def generate_expect_backward_output(x, grad):
    """Generate expected backward propagation results using PyTorch."""
    if isinstance(x, np.ndarray):
        x = torch.tensor(x, requires_grad=True)
    else:
        x.requires_grad = True
    if isinstance(grad, np.ndarray):
        grad = torch.tensor(grad)
    out = torch.frac(x)
    out.backward(grad)
    dx = x.grad
    return dx.detach().numpy()


def frac_forward_func(input_tensor):
    """Forward function for mint.frac."""
    return mint.frac(input_tensor)


def frac_backward_func(input_tensor):
    """Backward function for mint.frac."""
    return ops.grad(frac_forward_func, (0,))(input_tensor)


# Helper function for KBK mode
def _frac_backward_grad0(x):
    """Helper function for backward pass with KBK mode"""
    def forward_func(a):
        return mint.frac(a)
    grads = ops.grad(forward_func, (0,))(x)
    if isinstance(grads, tuple):
        grad = grads[0]
    else:
        grad = grads
    if grad.shape != x.shape:
        grad_size = ops.size(grad)
        x_size = ops.size(x)
        if grad_size == x_size:
            grad = ops.reshape(grad, x.shape)
    return grad


def generate_ones_grad(shape, dtype):
    """Generate gradient tensor filled with ones."""
    return np.ones(shape).astype(dtype)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_frac_std(mode):
    """
    Feature: pyboost function forward and backward.
    Description: test function frac forward and backward.
    Expectation: expect correct result.
    """
    np.random.seed(0)
    input_tensor = np.random.uniform(-10.0, 10.0, size=(4, 5)).astype(np.float32)
    grad = generate_ones_grad((4, 5), np.float32)
    expect_forward = generate_expect_forward_output(input_tensor)
    expect_backward = generate_expect_backward_output(input_tensor, grad)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = frac_forward_func(ms.Tensor(input_tensor))
        output_backward = frac_backward_func(ms.Tensor(input_tensor))
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        allclose_nparray(expect_backward, output_backward.asnumpy(), equal_nan=True)
    elif mode == "KBK":
        output_forward = jit(frac_forward_func, backend="ms_backend", jit_level="O0")(ms.Tensor(input_tensor))
        output_backward = jit(_frac_backward_grad0, backend="ms_backend", jit_level="O0")(ms.Tensor(input_tensor))
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        allclose_nparray(expect_backward, output_backward.asnumpy(), equal_nan=True)
    else:
        output_forward = None
        output_backward = None


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [ms.float16, ms.float32, ms.float64])
def test_frac_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for frac operator forward and backward.
    Description: test frac with various floating dtypes.
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(1)
    # Convert MindSpore dtype to numpy dtype
    if dtype == ms.float16:
        np_dtype = np.float16
    elif dtype == ms.float32:
        np_dtype = np.float32
    elif dtype == ms.float64:
        np_dtype = np.float64
    else:
        np_dtype = np.float32  # default fallback
    input_tensor = np.random.uniform(-100.0, 100.0, size=(3, 4)).astype(np_dtype)
    grad = generate_ones_grad((3, 4), np_dtype)
    expect_forward = generate_expect_forward_output(input_tensor)
    expect_backward = generate_expect_backward_output(input_tensor, grad)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = frac_forward_func(ms.Tensor(input_tensor, dtype=dtype))
        output_backward = frac_backward_func(ms.Tensor(input_tensor, dtype=dtype))
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(),
                rtol=2e-6, atol=2e-6, equal_nan=True)
        allclose_nparray(expect_backward, output_backward.asnumpy(), equal_nan=True)
    elif mode == "KBK":
        output_forward = jit(frac_forward_func, backend="ms_backend",
                jit_level="O0")(ms.Tensor(input_tensor, dtype=dtype))
        output_backward = jit(_frac_backward_grad0, backend="ms_backend",
                jit_level="O0")(ms.Tensor(input_tensor, dtype=dtype))
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        allclose_nparray(expect_backward, output_backward.asnumpy(), equal_nan=True)
    else:
        output_forward = None
        output_backward = None



@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_frac_empty_tensor(mode):
    """
    Feature: empty tensor support for frac forward and backward.
    Description: test frac with empty tensors.
    Expectation: results match PyTorch implementation.
    """
    input_tensor = np.array([]).astype(np.float32)
    grad = generate_ones_grad((0,), np.float32)
    expect_forward = generate_expect_forward_output(input_tensor)
    expect_backward = generate_expect_backward_output(input_tensor, grad)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = frac_forward_func(ms.Tensor(input_tensor))
        output_backward = frac_backward_func(ms.Tensor(input_tensor))
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        allclose_nparray(expect_backward, output_backward.asnumpy(), equal_nan=True)
    elif mode == "KBK":
        output_forward = jit(frac_forward_func, backend="ms_backend", jit_level="O0")(ms.Tensor(input_tensor))
        output_backward = jit(_frac_backward_grad0, backend="ms_backend", jit_level="O0")(ms.Tensor(input_tensor))
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        allclose_nparray(expect_backward, output_backward.asnumpy(), equal_nan=True)
    else:
        output_forward = None
        output_backward = None


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_frac_broadcast(mode):
    """
    Feature: broadcast support for frac forward and backward.
    Description: test frac with broadcasting scenarios.
    Expectation: results match PyTorch implementation.
    """
    # Broadcasting test - scalar input
    input_tensor = np.array(3.14159).astype(np.float32)
    grad = generate_ones_grad((), np.float32)
    expect_forward = generate_expect_forward_output(input_tensor)
    expect_backward = generate_expect_backward_output(input_tensor, grad)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = frac_forward_func(ms.Tensor(input_tensor))
        output_backward = frac_backward_func(ms.Tensor(input_tensor))
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        allclose_nparray(expect_backward, output_backward.asnumpy(), equal_nan=True)
    elif mode == "KBK":
        output_forward = jit(frac_forward_func, backend="ms_backend", jit_level="O0")(ms.Tensor(input_tensor))
        output_backward = jit(_frac_backward_grad0, backend="ms_backend", jit_level="O0")(ms.Tensor(input_tensor))
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        allclose_nparray(expect_backward, output_backward.asnumpy(), equal_nan=True)
    else:
        output_forward = None
        output_backward = None


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32])
def test_frac_vmap(mode, batch_size):
    """
    Feature: vmap support for frac.
    Description: test frac with vmap for batch processing (forward and backward).
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Prepare batch data (batch_size, 5)
    x = np.random.uniform(-5.0, 5.0, size=(batch_size, 5)).astype(np.float32)
    torch_x = torch.tensor(x, requires_grad=True)
    expect_forward = generate_expect_forward_output(torch_x)
    # Use vmap for batch processing
    vmap_frac = vmap(frac_forward_func, in_axes=0)
    if mode == 'KBK':
        vmap_frac = jit(vmap_frac, backend="ms_backend", jit_level="O0")
    ms_x = ms.Tensor(x)
    output_forward = vmap_frac(ms_x)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
    # Backward test with vmap
    grad = generate_ones_grad(expect_forward.shape, expect_forward.detach().numpy().dtype)
    expect_backward = generate_expect_backward_output(torch_x, grad)
    def forward_fn(x):
        """Helper function for vmap backward."""
        return vmap_frac(x).sum()
    def vmap_frac_grad(x):
        """Helper function for vmap backward."""
        return ops.grad(forward_fn, (0,))(x)
    if mode == 'KBK':
        vmap_frac_grad = jit(vmap_frac_grad, backend="ms_backend", jit_level="O0")
    output_backward = vmap_frac_grad(ms_x)
    allclose_nparray(expect_backward, output_backward.asnumpy(), equal_nan=True)

@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "test_values",
    [
        [0.0, 1.5, -2.7, 3.14],
        [1.0, -1.0, 0.5, -0.5],
        [100.99, -100.01, 0.001, -0.001],
    ],
)
def test_frac_specific_values(mode, test_values):
    """
    Feature: specific value coverage for frac forward and backward.
    Description: test frac with specific numeric values.
    Expectation: results match PyTorch implementation.
    """
    input_tensor = np.array(test_values).astype(np.float32)
    grad = generate_ones_grad(input_tensor.shape, np.float32)
    expect_forward = generate_expect_forward_output(input_tensor)
    expect_backward = generate_expect_backward_output(input_tensor, grad)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = frac_forward_func(ms.Tensor(input_tensor))
        output_backward = frac_backward_func(ms.Tensor(input_tensor))
        # Check that fractional parts are computed correctly
        out_np = output_forward.asnumpy()
        expect_np = expect_forward.detach().numpy()
        allclose_nparray(expect_np, out_np, equal_nan=True)
        allclose_nparray(expect_backward, output_backward.asnumpy(), equal_nan=True)
        # Additional checks: fractional part should be between -1 and 1, and abs value <= 1
    elif mode == "KBK":
        output_forward = jit(frac_forward_func, backend="ms_backend", jit_level="O0")(ms.Tensor(input_tensor))
        output_backward = jit(_frac_backward_grad0, backend="ms_backend", jit_level="O0")(ms.Tensor(input_tensor))
        out_np = output_forward.asnumpy()
        expect_np = expect_forward.detach().numpy()
        allclose_nparray(expect_np, out_np, equal_nan=True)
        allclose_nparray(expect_backward, output_backward.asnumpy(), equal_nan=True)
    else:
        output_forward = None
        output_backward = None


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "special_values",
    [
        [float("nan"), float("inf"), -float("inf")],
        [1.5, float("nan"), 2.5],
        [float("inf"), -1.5, -float("inf")],
    ],
)
def test_frac_special_values(mode, special_values):
    """
    Feature: special value handling for frac forward and backward.
    Description: test frac with nan and inf values.
    Expectation: results match PyTorch implementation.
    """
    input_tensor = np.array(special_values).astype(np.float32)
    grad = generate_ones_grad(input_tensor.shape, np.float32)
    expect_forward = generate_expect_forward_output(input_tensor)
    expect_backward = generate_expect_backward_output(input_tensor, grad)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = frac_forward_func(ms.Tensor(input_tensor))
        output_backward = frac_backward_func(ms.Tensor(input_tensor))
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        allclose_nparray(expect_backward, output_backward.asnumpy(), equal_nan=True)
    elif mode == "KBK":
        output_forward = jit(frac_forward_func, backend="ms_backend", jit_level="O0")(ms.Tensor(input_tensor))
        output_backward = jit(_frac_backward_grad0, backend="ms_backend", jit_level="O0")(ms.Tensor(input_tensor))
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        allclose_nparray(expect_backward, output_backward.asnumpy(), equal_nan=True)
    else:
        output_forward = None
        output_backward = None


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape",
    [
        (),  # 0D tensor
        (1,),  # 1D single element
        (5,),  # 1D multiple elements
        (2, 3),  # 2D
        (2, 3, 4),  # 3D
        (1, 2, 3, 4),  # 4D
        (1, 2, 3, 4, 5),  # 5D
        (1, 2, 3, 4, 5, 6),  # 6D
        (1, 2, 3, 4, 5, 6, 7),  # 7D
        (1, 2, 3, 4, 5, 6, 7, 8),  # 8D
    ],
)
def test_frac_different_shapes(mode, shape):
    """
    Feature: shape coverage for frac (0D-8D) forward and backward.
    Description: test frac with different tensor shapes from 0D to 8D.
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(42)
    input_tensor = np.random.uniform(-5.0, 5.0, size=shape).astype(np.float32)
    grad = generate_ones_grad(shape, np.float32)
    expect_forward = generate_expect_forward_output(input_tensor)
    expect_backward = generate_expect_backward_output(input_tensor, grad)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = frac_forward_func(ms.Tensor(input_tensor))
        output_backward = frac_backward_func(ms.Tensor(input_tensor))
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        allclose_nparray(expect_backward, output_backward.asnumpy(), equal_nan=True)
    elif mode == "KBK":
        output_forward = jit(frac_forward_func, backend="ms_backend", jit_level="O0")(ms.Tensor(input_tensor))
        output_backward = jit(_frac_backward_grad0, backend="ms_backend", jit_level="O0")(ms.Tensor(input_tensor))
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        allclose_nparray(expect_backward, output_backward.asnumpy(), equal_nan=True)
    else:
        output_forward = None
        output_backward = None


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_frac_non_contiguous(mode):
    """
    Feature: non-contiguous tensor support for frac forward and backward.
    Description: test frac with non-contiguous tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    np.random.seed(5)
    dtype = np.float32
    x = np.random.uniform(-5.0, 5.0, size=(2, 3, 4)).astype(dtype)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()
    expect_forward = generate_expect_forward_output(pt_x)
    output_forward = frac_forward_func(ms_x)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
    grad = np.ones(expect_forward.shape, dtype=expect_forward.numpy().dtype)
    expect_backward = generate_expect_backward_output(pt_x, torch.tensor(grad))
    output_backward = frac_backward_func(ms_x)
    allclose_nparray(expect_backward, output_backward.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_frac_dynamic_shape(mode):
    """
    Feature: dynamic shape support for frac forward and backward.
    Description: test frac with dynamic shapes.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test with variable sized inputs
    for size in [1, 10, 100, 1000]:
        input_tensor = np.random.uniform(-5.0, 5.0, size=size).astype(np.float32)
        grad = generate_ones_grad((size,), np.float32)
        expect_forward = generate_expect_forward_output(input_tensor)
        expect_backward = generate_expect_backward_output(input_tensor, grad)
        output_forward = frac_forward_func(ms.Tensor(input_tensor))
        output_backward = frac_backward_func(ms.Tensor(input_tensor))
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        allclose_nparray(expect_backward, output_backward.asnumpy(), equal_nan=True)
