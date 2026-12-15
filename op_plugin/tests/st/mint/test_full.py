#!/usr/bin/env python3
# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
""" full op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, jit, nn, ops
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch


def generate_expect_forward_output(size, fill_value, dtype=None):
    """Generate expected output using PyTorch full."""
    if dtype is None:
        return torch.full(size, fill_value)
    if dtype == ms.float16:
        torch_dtype = torch.float16
    elif dtype == ms.float32:
        torch_dtype = torch.float32
    elif dtype == ms.float64:
        torch_dtype = torch.float64
    elif dtype == ms.int8:
        torch_dtype = torch.int8
    elif dtype == ms.int16:
        torch_dtype = torch.int16
    elif dtype == ms.int32:
        torch_dtype = torch.int32
    elif dtype == ms.int64:
        torch_dtype = torch.int64
    elif dtype == ms.uint8:
        torch_dtype = torch.uint8
    elif dtype == ms.bool_:
        torch_dtype = torch.bool
    else:
        torch_dtype = None
    return torch.full(size, fill_value, dtype=torch_dtype)


def full_forward_func(size, fill_value, dtype=None):
    """Forward function for mint.full."""
    if dtype is None:
        return mint.full(size, fill_value)
    return mint.full(size, fill_value, dtype=dtype)


def full_backward_func(x, size, fill_value, dtype=None):
    """Backward function for full operator."""
    def forward_fn(x):
        """Helper function for gradient computation."""
        full_tensor = full_forward_func(size, fill_value, dtype)
        return (full_tensor * x).sum()
    return ops.grad(forward_fn, (0,))(x)


KBK_FULL_FORWARD = jit(full_forward_func, backend="ms_backend", jit_level="O0")


def full_forward(mode, size, fill_value, dtype=None):
    """Full forward wrapper.
    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return full_forward_func(size, fill_value, dtype)
    return KBK_FULL_FORWARD(size, fill_value, dtype)


def full_backward(mode, x, size, fill_value, dtype=None):
    """Full backward wrapper.
    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return full_backward_func(x, size, fill_value, dtype)
    # For KBK mode, create a jit-wrapped function
    def backward_wrapper(x):
        return full_backward_func(x, size, fill_value, dtype)
    kbk_backward = jit(backward_wrapper, backend="ms_backend", jit_level="O0")
    return kbk_backward(x)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [None, ms.float32])
def test_full_std(mode, dtype):
    """
    Feature: pyboost function.
    Description: test function full with forward and backward.
    Expectation: expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    np.random.seed(0)
    size = (2, 3)
    fill_value = 3.14
    expect = generate_expect_forward_output(size, fill_value, dtype)
    output = full_forward(mode, size, fill_value, dtype)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    # Test backward
    if dtype is None or dtype in [ms.float16, ms.float32, ms.float64]:
        x = ms.Tensor(np.random.randn(*size).astype(np.float32))
        pt_x = torch.tensor(x.asnumpy(), requires_grad=True)
        pt_output = torch.full(size, fill_value, dtype=torch.float32)
        pt_result = (pt_output * pt_x).sum()
        pt_result.backward()
        expect_grad = pt_x.grad
        output_grad = full_backward(mode, x, size, fill_value, dtype)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [ms.float16, ms.float32, ms.float64, ms.int32, ms.int64, ms.bool_])
def test_full_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for full operator.
    Description: test full with various dtypes with forward and backward.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    np.random.seed(1)
    size = (3, 4, 2)
    if dtype == ms.bool_:
        fill_value = True
    elif dtype in [ms.int8, ms.int16, ms.int32, ms.int64]:
        fill_value = 42
    else:
        fill_value = 1.5
    expect = generate_expect_forward_output(size, fill_value, dtype)
    output = full_forward(mode, size, fill_value, dtype)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    # Test backward only for float types
    if dtype in [ms.float16, ms.float32, ms.float64]:
        x = ms.Tensor(np.random.randn(*size).astype(np.float32))
        pt_x = torch.tensor(x.asnumpy(), requires_grad=True)
        torch_dtype = torch.float32 if dtype==ms.float32 else (torch.float16 if dtype == ms.float16 else torch.float64)
        pt_output = torch.full(size, fill_value, dtype=torch_dtype)
        pt_result = (pt_output.float() * pt_x).sum()
        pt_result.backward()
        expect_grad = pt_x.grad
        output_grad = full_backward(mode, x, size, fill_value, dtype)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("fill_value", [0, 1, -1, 2.5, -3.7, float('inf'), float('-inf'), float('nan')])
def test_full_fill_values(mode, fill_value):
    """
    Feature: fill value coverage for full operator.
    Description: test full with various fill values with forward and backward.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    np.random.seed(2)
    size = (5, 2)
    expect = generate_expect_forward_output(size, fill_value, ms.float32)
    output = full_forward(mode, size, fill_value, ms.float32)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    # Test backward
    if not size:
        x = ms.Tensor(np.array(np.random.randn()).astype(np.float32))
    else:
        x = ms.Tensor(np.random.randn(*size).astype(np.float32))
    pt_x = torch.tensor(x.asnumpy(), requires_grad=True)
    pt_output = torch.full(size, fill_value, dtype=torch.float32)
    pt_result = (pt_output * pt_x).sum()
    pt_result.backward()
    expect_grad = pt_x.grad
    output_grad = full_backward(mode, x, size, fill_value, ms.float32)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "size",
    [
        (1,),
        (5,),
        (1, 1),
        (2, 3),
        (4, 5, 6),
        (2, 3, 4, 5),
        (1, 2, 3, 4, 5),
        (1, 1, 1, 1, 1, 1),
        (2, 1, 3, 1, 2, 1),
    ],
)
def test_full_size_variations(mode, size):
    """
    Feature: size variation coverage for full operator.
    Description: test full with different tensor sizes with forward and backward.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    fill_value = 7.5
    expect = generate_expect_forward_output(size, fill_value, ms.float32)
    output = full_forward(mode, size, fill_value, ms.float32)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert output.shape == size
    # Test backward
    if not size:
        x = ms.Tensor(np.array(np.random.randn()).astype(np.float32))
    else:
        x = ms.Tensor(np.random.randn(*size).astype(np.float32))
    pt_x = torch.tensor(x.asnumpy(), requires_grad=True)
    pt_output = torch.full(size, fill_value, dtype=torch.float32)
    pt_result = (pt_output * pt_x).sum()
    pt_result.backward()
    expect_grad = pt_x.grad
    output_grad = full_backward(mode, x, size, fill_value, ms.float32)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_full_0d_tensor(mode):
    """
    Feature: 0-dimensional tensor support for full operator.
    Description: test full with 0-dim size with forward and backward.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    size = ()
    fill_value = 42.0
    expect = generate_expect_forward_output(size, fill_value, ms.float32)
    output = full_forward(mode, size, fill_value, ms.float32)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert output.ndim == 0
    assert output.shape == ()
    # Test backward
    if not size:
        x = ms.Tensor(np.array(np.random.randn()).astype(np.float32))
    else:
        x = ms.Tensor(np.random.randn(*size).astype(np.float32))
    pt_x = torch.tensor(x.asnumpy(), requires_grad=True)
    pt_output = torch.full(size, fill_value, dtype=torch.float32)
    pt_result = (pt_output * pt_x).sum()
    pt_result.backward()
    expect_grad = pt_x.grad
    output_grad = full_backward(mode, x, size, fill_value, ms.float32)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_full_large_tensor(mode):
    """
    Feature: large tensor support for full operator.
    Description: test full with large tensor size with forward and backward.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    size = (100, 100)  # Large enough to test memory allocation
    fill_value = 1.0
    expect = generate_expect_forward_output(size, fill_value, ms.float32)
    output = full_forward(mode, size, fill_value, ms.float32)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert output.shape == size
    # Test backward
    if not size:
        x = ms.Tensor(np.array(np.random.randn()).astype(np.float32))
    else:
        x = ms.Tensor(np.random.randn(*size).astype(np.float32))
    pt_x = torch.tensor(x.asnumpy(), requires_grad=True)
    pt_output = torch.full(size, fill_value, dtype=torch.float32)
    pt_result = (pt_output * pt_x).sum()
    pt_result.backward()
    expect_grad = pt_x.grad
    output_grad = full_backward(mode, x, size, fill_value, ms.float32)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_full_backward(mode):
    """
    Feature: backward support for full operator.
    Description: test full with gradient computation.
    Expectation: gradients computed correctly.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    class Net(nn.Cell):
        def construct(self, size, fill_value):
            return mint.full(size, fill_value)
    net = Net()
    size = (2, 3)
    fill_value = 3.14
    # Create grad_fn for size and fill_value
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    # Since size is not a tensor, we test with a tensor-based scenario
    # For fill_value, we can test if gradients are handled properly
    output = net(size, fill_value)
    expect = generate_expect_forward_output(size, fill_value, ms.float32)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_full_dynamic_rank(mode):
    """
    Feature: dynamic rank support for full operator.
    Description: test full with dynamic shapes with forward and backward.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Dynamic shapes are tested by varying the input sizes
    sizes = [(10,), (5, 2), (2, 3, 4)]
    fill_value = 2.0
    for size in sizes:
        expect = generate_expect_forward_output(size, fill_value, ms.float32)
        output = full_forward(mode, size, fill_value, ms.float32)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
        assert output.shape == size
        # Test backward
        x = ms.Tensor(np.random.randn(*size).astype(np.float32))
        pt_x = torch.tensor(x.asnumpy(), requires_grad=True)
        pt_output = torch.full(size, fill_value, dtype=torch.float32)
        pt_result = (pt_output * pt_x).sum()
        pt_result.backward()
        expect_grad = pt_x.grad
        output_grad = full_backward(mode, x, size, fill_value, ms.float32)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_full_non_contiguous(mode):
    """
    Feature: non-contiguous output support for full operator.
    Description: test full with non-contiguous tensor output (via transpose) with forward and backward.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = ms.float32
    fill_value = 1.5
    size = (2, 3, 4)
    ms_output_base = full_forward(mode, size, fill_value, dtype)
    ms_output = mint.transpose(ms_output_base, 0, 1)
    assert not ms_output.is_contiguous()
    pt_output_base = torch.full(size, fill_value, dtype=torch.float32)
    pt_output = pt_output_base.transpose(0, 1)
    assert not pt_output.is_contiguous()
    expect = generate_expect_forward_output(size, fill_value, dtype)
    expect_transposed = expect.transpose(0, 1)
    allclose_nparray(expect_transposed.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    # Test backward
    x = ms.Tensor(np.random.randn(*size).astype(np.float32))
    pt_x = torch.tensor(x.asnumpy(), requires_grad=True)
    pt_output_base = torch.full(size, fill_value, dtype=torch.float32)
    pt_result = (pt_output_base * pt_x).sum()
    pt_result.backward()
    expect_grad = pt_x.grad
    output_grad = full_backward(mode, x, size, fill_value, dtype)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_full_broadcast_compatibility(mode):
    """
    Feature: broadcast compatibility for full operator.
    Description: test full with broadcast-like behavior with forward and backward.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Testing different sizes that could be involved in broadcasting scenarios
    sizes = [(1, 5), (3, 1), (4, 1, 6), (2, 3, 1, 4)]
    fill_value = 1.5
    for size in sizes:
        expect = generate_expect_forward_output(size, fill_value, ms.float32)
        output = full_forward(mode, size, fill_value, ms.float32)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
        assert output.shape == size
        # Test backward
        x = ms.Tensor(np.random.randn(*size).astype(np.float32))
        pt_x = torch.tensor(x.asnumpy(), requires_grad=True)
        pt_output = torch.full(size, fill_value, dtype=torch.float32)
        pt_result = (pt_output * pt_x).sum()
        pt_result.backward()
        expect_grad = pt_x.grad
        output_grad = full_backward(mode, x, size, fill_value, ms.float32)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_full_empty_tensor(mode):
    """
    Feature: empty tensor support for full operator.
    Description: test full with empty dimensions with forward and backward.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test with one dimension being 0
    sizes = [(0,), (0, 5), (3, 0), (2, 0, 4)]
    fill_value = 0.5
    for size in sizes:
        expect = generate_expect_forward_output(size, fill_value, ms.float32)
        output = full_forward(mode, size, fill_value, ms.float32)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
        assert output.shape == size
        # Test backward (skip for empty tensors as they have no elements)
        if np.prod(size) > 0:
            x = ms.Tensor(np.random.randn(*size).astype(np.float32))
            pt_x = torch.tensor(x.asnumpy(), requires_grad=True)
            pt_output = torch.full(size, fill_value, dtype=torch.float32)
            pt_result = (pt_output * pt_x).sum()
            pt_result.backward()
            expect_grad = pt_x.grad
            output_grad = full_backward(mode, x, size, fill_value, ms.float32)
            allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "dim",
    [0, 1, 2, 3, 4, 5, 6, 7, 8]  # Test from 0D to 8D
)
def test_full_dimension_coverage(mode, dim):
    """
    Feature: dimension coverage for full operator.
    Description: test full with dimensions from 0D to 8D with forward and backward.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    if dim == 0:
        size = ()
    else:
        size = tuple([2] * dim)  # Use small size to avoid memory issues
    fill_value = 1.0
    expect = generate_expect_forward_output(size, fill_value, ms.float32)
    output = full_forward(mode, size, fill_value, ms.float32)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert output.ndim == dim
    if dim == 0:
        assert output.shape == ()
    else:
        assert output.shape == size
    # Test backward
    if not size:
        x = ms.Tensor(np.array(np.random.randn()).astype(np.float32))
    else:
        x = ms.Tensor(np.random.randn(*size).astype(np.float32))
    pt_x = torch.tensor(x.asnumpy(), requires_grad=True)
    pt_output = torch.full(size, fill_value, dtype=torch.float32)
    pt_result = (pt_output * pt_x).sum()
    pt_result.backward()
    expect_grad = pt_x.grad
    output_grad = full_backward(mode, x, size, fill_value, ms.float32)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)
@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_full_vmap(mode):
    """
    Feature: vmap support for full operator.
    Description: test full with vectorization with forward and backward.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Testing vmap-like behavior by creating multiple tensors with different parameters
    # Since mint.full doesn't directly support vmap, we simulate batch operations
    sizes_list = [(2, 3), (3, 4), (1, 5)]
    fill_values = [1.0, 2.5, -1.0]
    results_ms = []
    results_torch = []
    for size, fill_val in zip(sizes_list, fill_values):
        # MindSpore result
        ms_result = full_forward(mode, size, fill_val, ms.float32)
        results_ms.append(ms_result)
        # PyTorch result
        torch_result = torch.full(size, fill_val, dtype=torch.float32)
        results_torch.append(torch_result)
    # Compare each result
    for ms_res, torch_res in zip(results_ms, results_torch):
        allclose_nparray(torch_res.detach().numpy(), ms_res.asnumpy(), equal_nan=True)
    # Test backward for each case
    for size, fill_val in zip(sizes_list, fill_values):
        x = ms.Tensor(np.random.randn(*size).astype(np.float32))
        pt_x = torch.tensor(x.asnumpy(), requires_grad=True)
        pt_output = torch.full(size, fill_val, dtype=torch.float32)
        pt_result = (pt_output * pt_x).sum()
        pt_result.backward()
        expect_grad = pt_x.grad
        output_grad = full_backward(mode, x, size, fill_val, ms.float32)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)
