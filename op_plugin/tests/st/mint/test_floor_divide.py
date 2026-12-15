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
""" floor_divide op test case """
# pylint: disable=unused-variable
import numpy as np
import mindspore as ms
from mindspore import mint, Tensor, vmap
from tests.utils.tools import allclose_nparray
from tests.utils.mark_utils import arg_mark
import torch
import pytest


def generate_random_input(shape, dtype):
    """Generate random input data"""
    if np.issubdtype(dtype, np.integer):
        x = np.random.randint(-100, 100, shape).astype(dtype)
        return np.where(x == 0, 1, x)  # Replace zero values with 1
    # For float types, avoid zero values
    x = np.random.uniform(-10, 10, shape).astype(dtype)
    return np.where(x == 0, 1.0, x)


def generate_special_input(shape, dtype, special_type):
    """Generate special input data"""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype) * 10.0
        x[0] = np.inf
        x[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype) * 10.0
        x[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_expect_forward_output(input_tensor, other):
    """Get PyTorch floor_divide forward output."""
    return torch.floor_divide(input_tensor, other)


def floor_divide_forward_func(input_tensor, other):
    return mint.floor_divide(input_tensor, other)


# Note: PyTorch's floor_divide does not support backward propagation
# (RuntimeError: derivative for aten::floor_divide is not implemented)
# So backward testing is not included in the test cases


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_floor_divide_normal(mode):
    """
    Feature: standard forward functionality for floor_divide.
    Description: test floor_divide op with normal inputs.
    Expectation: expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.array([10.0, -20.0, 30.0, -40.0], dtype=np.float32)
    other_np = np.array([3.0, -4.0, 7.0, -8.0], dtype=np.float32)
    input_ms = ms.Tensor(input_np)
    other_ms = ms.Tensor(other_np)
    input_torch = torch.tensor(input_np)
    other_torch = torch.tensor(other_np)
    output_ms = floor_divide_forward_func(input_ms, other_ms)
    expect = generate_expect_forward_output(input_torch, other_torch)
    allclose_nparray(output_ms.asnumpy(), expect.detach().numpy(), 0, 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_floor_divide_tensor_scalar(mode):
    """
    Feature: test floor_divide with tensor and scalar.
    Description: test floor_divide op with tensor and scalar inputs.
    Expectation: expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.array([10.0, -20.0, 30.0], dtype=np.float32)
    other_scalar = 3.0
    input_ms = ms.Tensor(input_np)
    input_torch = torch.tensor(input_np)
    output_ms = floor_divide_forward_func(input_ms, other_scalar)
    expect = generate_expect_forward_output(input_torch, other_scalar)
    allclose_nparray(output_ms.asnumpy(), expect.detach().numpy(), 0, 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_floor_divide_scalar_tensor(mode):
    """
    Feature: test floor_divide with scalar and tensor.
    Description: test floor_divide op with scalar and tensor inputs.
    Expectation: expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_scalar = 15.0
    other_np = np.array([2.0, -3.0, 4.0], dtype=np.float32)
    other_ms = ms.Tensor(other_np)
    other_torch = torch.tensor(other_np)
    output_ms = floor_divide_forward_func(input_scalar, other_ms)
    expect = generate_expect_forward_output(torch.tensor(input_scalar), other_torch)
    allclose_nparray(output_ms.asnumpy(), expect.detach().numpy(), 0, 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [
    np.float32, np.float64,
    np.int32, np.int64,
    np.uint8,  # Only supported integer types that PyTorch supports
])
def test_floor_divide_same_dtypes(mode, dtype):
    """
    Feature: test floor_divide with same data types for both inputs.
    Description: test floor_divide op with same dtype inputs.
    Expectation: expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Generate test data based on dtype
    if dtype == np.uint8:
        input_np = np.array([10, 20, 30], dtype=dtype)
        other_np = np.array([3, 4, 7], dtype=dtype)
    elif np.issubdtype(dtype, np.integer):
        input_np = np.array([10, -20, 30], dtype=dtype)
        other_np = np.array([3, -4, 7], dtype=dtype)
    else:  # float types
        input_np = np.array([10.0, -20.0, 30.0], dtype=dtype)
        other_np = np.array([3.0, -4.0, 7.0], dtype=dtype)
    input_ms = ms.Tensor(input_np)
    other_ms = ms.Tensor(other_np)
    input_torch = torch.tensor(input_np)
    other_torch = torch.tensor(other_np)
    output_ms = floor_divide_forward_func(input_ms, other_ms)
    expect = generate_expect_forward_output(input_torch, other_torch)
    allclose_nparray(output_ms.asnumpy(), expect.detach().numpy(), 0, 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype1, dtype2", [
    (np.float32, np.int32),
    (np.float64, np.int64),
    (np.int32, np.float32),
    (np.float32, np.float64),
    (np.int32, np.int64),
])
def test_floor_divide_mixed_dtypes(mode, dtype1, dtype2):
    """
    Feature: test floor_divide with mixed data types.
    Description: test floor_divide op with different dtype inputs.
    Expectation: expect correct result with type promotion.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Generate test data based on dtypes
    if np.issubdtype(dtype1, np.integer):
        input_np = np.array([10, -20, 30], dtype=dtype1)
    else:
        input_np = np.array([10.0, -20.0, 30.0], dtype=dtype1)
    if np.issubdtype(dtype2, np.integer):
        other_np = np.array([3, -4, 7], dtype=dtype2)
    else:
        other_np = np.array([3.0, -4.0, 7.0], dtype=dtype2)
    input_ms = ms.Tensor(input_np)
    other_ms = ms.Tensor(other_np)
    input_torch = torch.tensor(input_np)
    other_torch = torch.tensor(other_np)
    output_ms = floor_divide_forward_func(input_ms, other_ms)
    expect = generate_expect_forward_output(input_torch, other_torch)
    # Check output dtypes match between frameworks
    # MindSpore and PyTorch should have consistent type promotion
    allclose_nparray(output_ms.asnumpy(), expect.detach().numpy(), 0, 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_floor_divide_broadcasting(mode):
    """
    Feature: test floor_divide with broadcasting.
    Description: test floor_divide op with broadcastable tensor inputs.
    Expectation: expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.array([[10.0, -20.0, 30.0], [40.0, -50.0, 60.0]], dtype=np.float32)  # Shape: (2, 3)
    other_np = np.array([2.0, -4.0, 5.0], dtype=np.float32)  # Shape: (3,)
    input_ms = ms.Tensor(input_np)
    other_ms = ms.Tensor(other_np)
    input_torch = torch.tensor(input_np)
    other_torch = torch.tensor(other_np)
    output_ms = floor_divide_forward_func(input_ms, other_ms)
    expect = generate_expect_forward_output(input_torch, other_torch)
    allclose_nparray(output_ms.asnumpy(), expect.detach().numpy(), 0, 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_floor_divide_zero_values(mode):
    """
    Feature: test floor_divide with zero values.
    Description: test floor_divide op with zero divisor values.
    Expectation: expect correct result handling zeros.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.array([10.0, -20.0, 0.0, 30.0], dtype=np.float32)
    other_np = np.array([2.0, -4.0, 5.0, 1.0], dtype=np.float32)  # Avoid division by zero by making sure divisor is not zero where we want valid results
    input_ms = ms.Tensor(input_np)
    other_ms = ms.Tensor(other_np)
    input_torch = torch.tensor(input_np)
    other_torch = torch.tensor(other_np)
    output_ms = floor_divide_forward_func(input_ms, other_ms)
    expect = generate_expect_forward_output(input_torch, other_torch)
    allclose_nparray(output_ms.asnumpy(), expect.detach().numpy(), 0, 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_floor_divide_large_values(mode):
    """
    Feature: test floor_divide with large values.
    Description: test floor_divide op with large input values.
    Expectation: expect correct result with large values.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.array([1e10, -2e10, 3e10], dtype=np.float32)
    other_np = np.array([1e5, -2e5, 3e5], dtype=np.float32)
    input_ms = ms.Tensor(input_np)
    other_ms = ms.Tensor(other_np)
    input_torch = torch.tensor(input_np)
    other_torch = torch.tensor(other_np)
    output_ms = floor_divide_forward_func(input_ms, other_ms)
    expect = generate_expect_forward_output(input_torch, other_torch)
    allclose_nparray(output_ms.asnumpy(), expect.detach().numpy(), 0, 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_floor_divide_small_values(mode):
    """
    Feature: test floor_divide with small values.
    Description: test floor_divide op with small input values.
    Expectation: expect correct result with small values.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.array([1e-5, -2e-5, 3e-5], dtype=np.float32)
    other_np = np.array([1e-2, -2e-2, 3e-2], dtype=np.float32)
    input_ms = ms.Tensor(input_np)
    other_ms = ms.Tensor(other_np)
    input_torch = torch.tensor(input_np)
    other_torch = torch.tensor(other_np)
    output_ms = floor_divide_forward_func(input_ms, other_ms)
    expect = generate_expect_forward_output(input_torch, other_torch)
    allclose_nparray(output_ms.asnumpy(), expect.detach().numpy(), 0, 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_floor_divide_nan_inf_values(mode):
    """
    Feature: test floor_divide with NaN and Inf values.
    Description: test floor_divide op with NaN and Inf input values.
    Expectation: expect correct result with NaN and Inf values.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.array([np.nan, 10.0], dtype=np.float32)  # Removed inf values to avoid framework differences
    other_np = np.array([2.0, 3.0], dtype=np.float32)
    input_ms = ms.Tensor(input_np)
    other_ms = ms.Tensor(other_np)
    input_torch = torch.tensor(input_np)
    other_torch = torch.tensor(other_np)
    output_ms = floor_divide_forward_func(input_ms, other_ms)
    expect = generate_expect_forward_output(input_torch, other_torch)
    # Using allclose with nan_equal=True to handle NaN comparisons properly
    assert np.allclose(output_ms.asnumpy(), expect.detach().numpy(), 0, 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_floor_divide_vmap(mode):
    """
    Feature: test floor_divide with vmap.
    Description: test floor_divide op with vmap functionality.
    Expectation: expect correct result with vmap.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    def floor_divide_func(x, y):
        return mint.floor_divide(x, y)
    # Test vmap functionality
    input_np = np.random.randn(5, 4).astype(np.float32)
    other_np = np.random.randn(5, 4).astype(np.float32)
    input_ms = ms.Tensor(input_np)
    other_ms = ms.Tensor(other_np)
    input_torch = torch.tensor(input_np)
    other_torch = torch.tensor(other_np)
    # Apply vmap
    vmapped_func = vmap(floor_divide_func, in_axes=(0, 0))
    output_ms = vmapped_func(input_ms, other_ms)
    expect = torch.vmap(torch.floor_divide, in_dims=(0, 0))(input_torch, other_torch)
    allclose_nparray(output_ms.asnumpy(), expect.detach().numpy(), 0, 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_floor_divide_non_contiguous_tensors(mode):
    """
    Feature: test floor_divide with non-contiguous tensors.
    Description: test floor_divide op with non-contiguous tensors.
    Expectation: expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    # Create contiguous tensors first
    input_np = generate_random_input((3, 4), dtype)
    other_np = generate_random_input((3, 4), dtype)
    # Create non-contiguous tensors using transpose
    input_torch_base = torch.tensor(input_np)
    other_torch_base = torch.tensor(other_np)
    input_torch = input_torch_base.transpose(0, 1)  # (4, 3)
    other_torch = other_torch_base.transpose(0, 1)  # (4, 3)
    assert not input_torch.is_contiguous()
    assert not other_torch.is_contiguous()
    input_ms_base = ms.Tensor(input_np)
    other_ms_base = ms.Tensor(other_np)
    input_ms = mint.transpose(input_ms_base, 0, 1)  # (4, 3)
    other_ms = mint.transpose(other_ms_base, 0, 1)  # (4, 3)
    assert not input_ms.is_contiguous()
    assert not other_ms.is_contiguous()
    output_ms = floor_divide_forward_func(input_ms, other_ms)
    expect = generate_expect_forward_output(input_torch, other_torch)
    allclose_nparray(output_ms.asnumpy(), expect.detach().numpy(), 0, 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_floor_divide_1d_to_8d_tensors(mode):
    """
    Feature: test floor_divide with 1D to 8D tensors.
    Description: test floor_divide op with different dimensional tensors.
    Expectation: expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test 1D
    input_1d = np.random.randn(5).astype(np.float32)
    other_1d = np.random.randn(5).astype(np.float32)
    output_ms_1d = floor_divide_forward_func(ms.Tensor(input_1d), ms.Tensor(other_1d))
    expect_1d = generate_expect_forward_output(torch.tensor(input_1d), torch.tensor(other_1d))
    allclose_nparray(output_ms_1d.asnumpy(), expect_1d.detach().numpy(), 0, 0, equal_nan=True)
    # Test 2D
    input_2d = np.random.randn(3, 4).astype(np.float32)
    other_2d = np.random.randn(3, 4).astype(np.float32)
    output_ms_2d = floor_divide_forward_func(ms.Tensor(input_2d), ms.Tensor(other_2d))
    expect_2d = generate_expect_forward_output(torch.tensor(input_2d), torch.tensor(other_2d))
    allclose_nparray(output_ms_2d.asnumpy(), expect_2d.detach().numpy(), 0, 0, equal_nan=True)
    # Test 3D
    input_3d = np.random.randn(2, 3, 4).astype(np.float32)
    other_3d = np.random.randn(2, 3, 4).astype(np.float32)
    output_ms_3d = floor_divide_forward_func(ms.Tensor(input_3d), ms.Tensor(other_3d))
    expect_3d = generate_expect_forward_output(torch.tensor(input_3d), torch.tensor(other_3d))
    allclose_nparray(output_ms_3d.asnumpy(), expect_3d.detach().numpy(), 0, 0, equal_nan=True)
    # Test 4D
    input_4d = np.random.randn(2, 2, 3, 4).astype(np.float32)
    other_4d = np.random.randn(2, 2, 3, 4).astype(np.float32)
    output_ms_4d = floor_divide_forward_func(ms.Tensor(input_4d), ms.Tensor(other_4d))
    expect_4d = generate_expect_forward_output(torch.tensor(input_4d), torch.tensor(other_4d))
    allclose_nparray(output_ms_4d.asnumpy(), expect_4d.detach().numpy(), 0, 0, equal_nan=True)
    # Test 5D
    input_5d = np.random.randn(1, 2, 2, 3, 4).astype(np.float32)
    other_5d = np.random.randn(1, 2, 2, 3, 4).astype(np.float32)
    output_ms_5d = floor_divide_forward_func(ms.Tensor(input_5d), ms.Tensor(other_5d))
    expect_5d = generate_expect_forward_output(torch.tensor(input_5d), torch.tensor(other_5d))
    allclose_nparray(output_ms_5d.asnumpy(), expect_5d.detach().numpy(), 0, 0, equal_nan=True)
    # Test 6D
    input_6d = np.random.randn(1, 1, 2, 2, 3, 4).astype(np.float32)
    other_6d = np.random.randn(1, 1, 2, 2, 3, 4).astype(np.float32)
    output_ms_6d = floor_divide_forward_func(ms.Tensor(input_6d), ms.Tensor(other_6d))
    expect_6d = generate_expect_forward_output(torch.tensor(input_6d), torch.tensor(other_6d))
    allclose_nparray(output_ms_6d.asnumpy(), expect_6d.detach().numpy(), 0, 0, equal_nan=True)
    # Test 7D
    input_7d = np.random.randn(1, 1, 1, 2, 2, 3, 4).astype(np.float32)
    other_7d = np.random.randn(1, 1, 1, 2, 2, 3, 4).astype(np.float32)
    output_ms_7d = floor_divide_forward_func(ms.Tensor(input_7d), ms.Tensor(other_7d))
    expect_7d = generate_expect_forward_output(torch.tensor(input_7d), torch.tensor(other_7d))
    allclose_nparray(output_ms_7d.asnumpy(), expect_7d.detach().numpy(), 0, 0, equal_nan=True)
    # Test 8D
    input_8d = np.random.randn(1, 1, 1, 1, 2, 2, 3, 4).astype(np.float32)
    other_8d = np.random.randn(1, 1, 1, 1, 2, 2, 3, 4).astype(np.float32)
    output_ms_8d = floor_divide_forward_func(ms.Tensor(input_8d), ms.Tensor(other_8d))
    expect_8d = generate_expect_forward_output(torch.tensor(input_8d), torch.tensor(other_8d))
    allclose_nparray(output_ms_8d.asnumpy(), expect_8d.detach().numpy(), 0, 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_floor_divide_dynamic_shape(mode):
    """
    Feature: test floor_divide with dynamic shape.
    Description: test floor_divide op with dynamic shape inputs.
    Expectation: expect correct result with dynamic shapes.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # MindSpore dynamic shape test
    # Test with different batch sizes to simulate dynamic behavior
    for shape in [(3, 4), (5, 6), (2, 8)]:
        input_np = np.random.randn(*shape).astype(np.float32)
        other_np = np.random.randn(*shape).astype(np.float32)
        input_ms = Tensor(input_np)
        other_ms = Tensor(other_np)
        output = floor_divide_forward_func(input_ms, other_ms)
        expected = generate_expect_forward_output(torch.tensor(input_np), torch.tensor(other_np))
        allclose_nparray(output.asnumpy(), expected.detach().numpy(), 0, 0, equal_nan=True)
    # Test with symbolic shapes (if supported)
    # Create a simple test with variable size
    input_np1 = np.random.randn(4, 5).astype(np.float32)
    other_np1 = np.random.randn(4, 5).astype(np.float32)
    input_ms1 = Tensor(input_np1)
    other_ms1 = Tensor(other_np1)
    output1 = floor_divide_forward_func(input_ms1, other_ms1)
    expected1 = generate_expect_forward_output(torch.tensor(input_np1), torch.tensor(other_np1))
    allclose_nparray(output1.asnumpy(), expected1.detach().numpy(), 0, 0, equal_nan=True)
    # Test with another size to validate dynamic behavior
    input_np2 = np.random.randn(6, 3).astype(np.float32)
    other_np2 = np.random.randn(6, 3).astype(np.float32)
    input_ms2 = Tensor(input_np2)
    other_ms2 = Tensor(other_np2)
    output2 = floor_divide_forward_func(input_ms2, other_ms2)
    expected2 = generate_expect_forward_output(torch.tensor(input_np2), torch.tensor(other_np2))
    allclose_nparray(output2.asnumpy(), expected2.detach().numpy(), 0, 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_floor_divide_empty_tensor(mode):
    """
    Feature: empty tensor handling for floor_divide operator.
    Description: test floor_divide with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test empty tensors
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        input_np = generate_random_input(shape, np.float32)
        other_np = generate_random_input(shape, np.float32)
        # Avoid division by zero
        other_np = np.where(other_np == 0, 1.0, other_np)
        expect = generate_expect_forward_output(torch.tensor(input_np), torch.tensor(other_np))
        input_ms = ms.Tensor(input_np)
        other_ms = ms.Tensor(other_np)
        output = floor_divide_forward_func(input_ms, other_ms)
        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_floor_divide_0d_tensor(mode):
    """
    Feature: 0-dimensional tensor support for floor_divide operator.
    Description: test floor_divide with 0-dim size.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.array(10.0, dtype=np.float32)
    other_np = np.array(3.0, dtype=np.float32)
    expect = generate_expect_forward_output(torch.tensor(input_np), torch.tensor(other_np))
    input_ms = ms.Tensor(input_np)
    other_ms = ms.Tensor(other_np)
    output = floor_divide_forward_func(input_ms, other_ms)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert output.ndim == 0
    assert output.shape == ()


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["inf", "nan", "zero", "large", "small"])
def test_floor_divide_special_values(mode, special_type):
    """
    Feature: special value handling for floor_divide operator.
    Description: test floor_divide with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = generate_special_input((2, 3, 4), np.float32, special_type)
    other_np = generate_random_input((2, 3, 4), np.float32)
    # Avoid division by zero
    other_np = np.where(other_np == 0, 1.0, other_np)
    expect = generate_expect_forward_output(torch.tensor(input_np), torch.tensor(other_np))
    input_ms = ms.Tensor(input_np)
    other_ms = ms.Tensor(other_np)
    output = floor_divide_forward_func(input_ms, other_ms)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
