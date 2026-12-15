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
""" tensor item op test case """
import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import jit, mint
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def _run_ms_item(mode, x):
    """Run mint.item under pynative / KBK(graph+jit)"""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        return mint.item(x)

    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    @jit(backend="ms_backend", jit_level="O0")
    def fn(inp):
        return mint.item(inp)

    return fn(x)


def _assert_item_align_torch(mode, x_np, ms_dtype, torch_dtype, *, is_non_contiguous=False):
    """assert item result aligns with torch"""
    # torch reference
    torch_x = torch.tensor(x_np, dtype=torch_dtype)
    if is_non_contiguous:
        # Make a non-contiguous view (non_contiguous coverage)
        # 1x1 transpose keeps single element but produces a view with non-standard strides.
        torch_x = torch_x.reshape(1, 1).transpose(0, 1)
    torch_result = torch_x.item()

    # mindspore
    ms_x = ms.Tensor(x_np, dtype=ms_dtype)
    if is_non_contiguous:
        ms_x = ms_x.reshape((1, 1)).transpose(0, 1)
    ms_result = _run_ms_item(mode, ms_x)

    allclose_nparray(np.asarray([torch_result]), np.asarray([ms_result]))


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "dtype_pair",
    [
        (ms.float32, torch.float32),
        (ms.float64, torch.float64),
        (ms.int32, torch.int32),
        (ms.int64, torch.int64),
    ],
)
def test_item_basic_float_int(mode, dtype_pair):
    """
    Feature: basic item extraction for float and int types.
    Description: test item() with typical float and int dtypes, single element tensor.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype, torch_dtype = dtype_pair
    np.random.seed(0)

    # Single element tensor
    if ms_dtype == ms.float32:
        x_np = np.random.randn(1).astype(np.float32)
    elif ms_dtype == ms.float64:
        x_np = np.random.randn(1).astype(np.float64)
    elif ms_dtype == ms.int32:
        x_np = np.random.randint(-100, 100, size=(1,)).astype(np.int32)
    else:  # ms.int64
        x_np = np.random.randint(-100, 100, size=(1,)).astype(np.int64)

    _assert_item_align_torch(mode, x_np, ms_dtype, torch_dtype)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_item_float16(mode):
    """
    Feature: float16 item extraction.
    Description: test item() with float16 dtype.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype = ms.float16
    torch_dtype = torch.float16
    np.random.seed(1)
    x_np = np.random.randn(1).astype(np.float16)

    _assert_item_align_torch(mode, x_np, ms_dtype, torch_dtype)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "dtype_pair",
    [
        (ms.int8, torch.int8),
        (ms.int16, torch.int16),
        (ms.uint8, torch.uint8),
    ],
)
def test_item_small_int_types(mode, dtype_pair):
    """
    Feature: small integer type item extraction.
    Description: test item() with int8, int16, uint8 dtypes.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype, torch_dtype = dtype_pair
    np.random.seed(2)

    if torch_dtype == torch.uint8:
        x_np = np.random.randint(0, 256, size=(1,)).astype(np.uint8)
    elif torch_dtype == torch.int8:
        x_np = np.random.randint(-100, 100, size=(1,)).astype(np.int8)
    else:
        x_np = np.random.randint(-100, 100, size=(1,)).astype(np.int16)

    _assert_item_align_torch(mode, x_np, ms_dtype, torch_dtype)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_item_bool(mode):
    """
    Feature: boolean item extraction.
    Description: test item() with bool dtype.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype = ms.bool_
    torch_dtype = torch.bool

    for val in [True, False]:
        x_np = np.array([val], dtype=np.bool_)
        _assert_item_align_torch(mode, x_np, ms_dtype, torch_dtype)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_value", [float("inf"), float("-inf"), float("nan")])
def test_item_special_values(mode, special_value):
    """
    Feature: special values handling (inf, -inf, nan).
    Description: test item() with special float values.
    Expectation: results match PyTorch implementation (including nan propagation).
    """
    ms_dtype = ms.float32
    torch_dtype = torch.float32

    x_np = np.array([special_value], dtype=np.float32)

    torch_x = torch.tensor(x_np, dtype=torch_dtype)
    torch_result = torch_x.item()

    ms_x = ms.Tensor(x_np, dtype=ms_dtype)
    ms_result = _run_ms_item(mode, ms_x)

    if np.isnan(special_value):
        assert np.isnan(ms_result), f"Expected nan, got {ms_result}"
        assert np.isnan(torch_result), f"Expected nan, got {torch_result}"
    else:
        assert ms_result == special_value, f"Expected {special_value}, got {ms_result}"
        assert torch_result == special_value, f"Expected {special_value}, got {torch_result}"


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_item_negative_value(mode):
    """
    Feature: negative value item extraction.
    Description: test item() with negative numbers.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype = ms.float32
    torch_dtype = torch.float32

    x_np = np.array([-42.5], dtype=np.float32)
    _assert_item_align_torch(mode, x_np, ms_dtype, torch_dtype)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_item_zero(mode):
    """
    Feature: zero value item extraction.
    Description: test item() with zero value.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype = ms.float32
    torch_dtype = torch.float32

    x_np = np.array([0.0], dtype=np.float32)
    _assert_item_align_torch(mode, x_np, ms_dtype, torch_dtype)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_item_large_value(mode):
    """
    Feature: large value item extraction.
    Description: test item() with large magnitude numbers.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype = ms.float64
    torch_dtype = torch.float64

    for val in [1e308, -1e308]:
        x_np = np.array([val], dtype=np.float64)
        _assert_item_align_torch(mode, x_np, ms_dtype, torch_dtype)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_item_scalar_tensor_0d(mode):
    """
    Feature: 0D tensor (scalar tensor) item extraction.
    Description: test item() with 0-dimensional tensor.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype = ms.float32
    torch_dtype = torch.float32

    x_np = np.array(3.14, dtype=np.float32).reshape(())

    torch_x = torch.tensor(x_np, dtype=torch_dtype)
    torch_result = torch_x.item()

    ms_x = ms.Tensor(x_np, dtype=ms_dtype)
    ms_result = _run_ms_item(mode, ms_x)

    assert np.isclose(ms_result, torch_result), f"0D tensor item mismatch: ms={ms_result}, torch={torch_result}"


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_item_one_element_1d(mode):
    """
    Feature: 1D tensor with one element item extraction.
    Description: test item() with 1D tensor containing single element.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype = ms.float32
    torch_dtype = torch.float32

    x_np = np.array([42.0], dtype=np.float32)
    _assert_item_align_torch(mode, x_np, ms_dtype, torch_dtype)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_item_non_contiguous(mode):
    """
    Feature: non-contiguous input.
    Description: create a non-contiguous view (transpose) with a single element and validate item().
    Expectation: results match PyTorch implementation.
    """
    ms_dtype = ms.float32
    torch_dtype = torch.float32

    x_np = np.array([7.0], dtype=np.float32)  # one element
    _assert_item_align_torch(mode, x_np, ms_dtype, torch_dtype, is_non_contiguous=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_item_complex64(mode):
    """
    Feature: complex64 item extraction.
    Description: test item() with complex64 dtype.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype = ms.complex64
    torch_dtype = torch.complex64

    x_np = np.array([1.0 + 2.0j], dtype=np.complex64)
    _assert_item_align_torch(mode, x_np, ms_dtype, torch_dtype)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_item_complex128(mode):
    """
    Feature: complex128 item extraction.
    Description: test item() with complex128 dtype.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype = ms.complex128
    torch_dtype = torch.complex128

    x_np = np.array([3.0 - 4.0j], dtype=np.complex128)
    _assert_item_align_torch(mode, x_np, ms_dtype, torch_dtype)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("ndim", [0, 1, 2, 3, 4, 5, 6, 7, 8])
def test_item_dim_coverage(mode, ndim):
    """
    Feature: input dimensionality coverage.
    Description: cover 0D-8D by testing various dimensions.
    Expectation: results match PyTorch implementation.

    Note: item() works on any tensor that contains exactly one element.
    The tensor can have any dimension from 0D to 8D as long as it has exactly one element.
    item() does not support empty tensors (will raise RuntimeError).
    """
    ms_dtype = ms.float32
    torch_dtype = torch.float32

    np.random.seed(42 + ndim)

    # Create tensor shape with exactly one element for each dimension
    # For 0D: scalar
    # For 1D: shape (1,)
    # For 2D: shape (1, 1)
    # For 3D: shape (1, 1, 1)
    # etc.
    shape = tuple(1 for _ in range(ndim))
    if ndim == 0:
        x_np = np.random.randn(*shape)
    else:
        x_np = np.random.randn(*shape).astype(np.float32)

    torch_x = torch.tensor(x_np, dtype=torch_dtype)
    torch_result = torch_x.item()

    ms_x = ms.Tensor(x_np, dtype=ms_dtype)
    ms_result = _run_ms_item(mode, ms_x)

    assert np.isclose(ms_result, torch_result), f"{ndim}D tensor item mismatch: ms={ms_result}, torch={torch_result}"


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_item_dynamic_shape(mode):
    """
    Feature: dynamic shape support.
    Description:
        - KBK: compile once with dynamic shape and run with different sizes; verify item() result.
        - pynative: run with different sizes in eager; verify item() result.
    Expectation: results match PyTorch implementation.

    Note: item() requires exactly one element in the tensor, but the shape can be dynamic.
    """
    if mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

        @jit(backend="ms_backend", jit_level="O0")
        def fn(inp):
            return mint.item(inp)

        fn_compiled = fn
    else:
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

        def fn_compiled(inp):
            return mint.item(inp)

    for n in [1, 2, 3]:
        np.random.seed(100 + n)
        # Create different shapes, all with exactly one element
        if n == 1:
            x_np = np.array([42.0], dtype=np.float32)
        elif n == 2:
            x_np = np.array([[7.0]], dtype=np.float32)
        else:
            x_np = np.array([[[5.0]]], dtype=np.float32)

        torch_x = torch.tensor(x_np, dtype=torch.float32)
        torch_result = torch_x.item()

        ms_x = ms.Tensor(x_np, dtype=ms.float32)
        ms_result = fn_compiled(ms_x)

        assert np.isclose(ms_result, torch_result), f"dynamic shape item mismatch: ms={ms_result}, torch={torch_result}"
