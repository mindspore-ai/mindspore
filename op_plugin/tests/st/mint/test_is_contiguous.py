#!/usr/bin/env python3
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
"""is_contiguous op test case (Tensor.is_contiguous)"""
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import context, mint
from tests.utils.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    """Generate random input data."""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-10, 10, size=shape).astype(dtype)
    return np.random.uniform(-10, 10, size=shape).astype(dtype)


def _set_mode(mode):
    """Set test mode."""
    ms.set_device("CPU")
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_is_contiguous_contiguous_tensor(mode):
    """
    Feature: is_contiguous on contiguous tensor.
    Description: Test Tensor.is_contiguous returns True for contiguous tensor.
    Expectation: Result matches PyTorch implementation.
    """
    _set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    ms_tensor = ms.Tensor(x)
    torch_tensor = torch.tensor(x)

    ms_result = ms_tensor.is_contiguous()
    torch_result = torch_tensor.is_contiguous()
    assert ms_result == torch_result


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_is_contiguous_non_contiguous_tensor(mode):
    """
    Feature: is_contiguous on non-contiguous tensor.
    Description: Test Tensor.is_contiguous returns False for non-contiguous tensor.
    Expectation: Result matches PyTorch implementation.
    """
    _set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)

    # Create non-contiguous tensor by slicing
    ms_base = ms.Tensor(x)
    ms_non_contiguous = ms_base[:, :, ::2]  # non-contiguous view
    assert not ms_non_contiguous.is_contiguous()

    torch_base = torch.tensor(x)
    torch_non_contiguous = torch_base[:, :, ::2]
    assert not torch_non_contiguous.is_contiguous()

    ms_result = ms_non_contiguous.is_contiguous()
    torch_result = torch_non_contiguous.is_contiguous()
    assert ms_result == torch_result


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_is_contiguous_transposed_tensor(mode):
    """
    Feature: is_contiguous on transposed tensor.
    Description: Test Tensor.is_contiguous returns False for transposed tensor.
    Expectation: Result matches PyTorch implementation.
    """
    _set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)

    # Create transposed tensor (non-contiguous)
    ms_base = ms.Tensor(x)
    ms_transposed = mint.transpose(ms_base, 0, 1)
    assert not ms_transposed.is_contiguous()

    torch_base = torch.tensor(x)
    torch_transposed = torch_base.transpose(0, 1)
    assert not torch_transposed.is_contiguous()

    ms_result = ms_transposed.is_contiguous()
    torch_result = torch_transposed.is_contiguous()
    assert ms_result == torch_result


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_is_contiguous_empty_tensor(mode):
    """
    Feature: is_contiguous on empty tensor.
    Description: Test Tensor.is_contiguous on empty tensors.
    Expectation: Result matches PyTorch implementation.
    """
    _set_mode(mode)
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = np.empty(shape, dtype=np.float32)
        ms_tensor = ms.Tensor(x)
        torch_tensor = torch.tensor(x)

        ms_result = ms_tensor.is_contiguous()
        torch_result = torch_tensor.is_contiguous()
        assert ms_result == torch_result


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [
    (),  # 0D
    (1,),  # 1D
    (2, 3),  # 2D
    (2, 3, 4),  # 3D
    (2, 2, 3, 4),  # 4D
    (2, 2, 2, 3, 4),  # 5D
    (2, 1, 2, 2, 3, 4),  # 6D
    (1, 2, 1, 2, 2, 3, 4),  # 7D
    (2, 1, 2, 1, 2, 2, 3, 4),  # 8D
])
def test_is_contiguous_dimensions(mode, shape):
    """
    Feature: is_contiguous dimension coverage.
    Description: Test Tensor.is_contiguous across 0D to 8D tensors.
    Expectation: Result matches PyTorch implementation.
    """
    _set_mode(mode)
    x = generate_random_input(shape, np.float32)
    ms_tensor = ms.Tensor(x)
    torch_tensor = torch.tensor(x)

    ms_result = ms_tensor.is_contiguous()
    torch_result = torch_tensor.is_contiguous()
    assert ms_result == torch_result


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int32, np.int64, np.bool_])
def test_is_contiguous_dtype_coverage(mode, dtype):
    """
    Feature: is_contiguous dtype coverage.
    Description: Test Tensor.is_contiguous with various dtypes.
    Expectation: Result matches PyTorch implementation.
    """
    _set_mode(mode)
    x = generate_random_input((3, 3), dtype)

    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.bool_: torch.bool,
    }

    ms_tensor = ms.Tensor(x)
    torch_tensor = torch.tensor(x, dtype=torch_dtype_map[dtype])

    ms_result = ms_tensor.is_contiguous()
    torch_result = torch_tensor.is_contiguous()
    assert ms_result == torch_result


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_is_contiguous_memory_format_default(mode):
    """
    Feature: is_contiguous with default memory_format.
    Description: Test Tensor.is_contiguous with default memory_format (contiguous_format).
    Expectation: Result matches PyTorch implementation.
    """
    _set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)

    # Test with contiguous tensor
    ms_contiguous = ms.Tensor(x)
    torch_contiguous = torch.tensor(x)
    assert ms_contiguous.is_contiguous() == torch_contiguous.is_contiguous()

    # Test with non-contiguous tensor
    ms_non_contiguous = ms_contiguous[:, :, ::2]
    torch_non_contiguous = torch_contiguous[:, :, ::2]
    assert ms_non_contiguous.is_contiguous() == torch_non_contiguous.is_contiguous()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_is_contiguous_single_element_tensor(mode):
    """
    Feature: is_contiguous on single element tensor.
    Description: Test Tensor.is_contiguous on scalar (0D) tensor.
    Expectation: Result matches PyTorch implementation.
    """
    _set_mode(mode)
    x = np.array(1.0, dtype=np.float32)
    ms_tensor = ms.Tensor(x)
    torch_tensor = torch.tensor(x)

    ms_result = ms_tensor.is_contiguous()
    torch_result = torch_tensor.is_contiguous()
    assert ms_result == torch_result
