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
""" scatter_ op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import numpy as np
import mindspore as ms
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import pytest


def generate_random_input(shape, dtype):
    """Generate random test data."""
    return np.random.randn(*shape).astype(dtype)


def scatter_src_forward_perf(input_x, dim, index, src):
    """Get MindSpore scatter_ src forward performance."""
    # Warm-up
    for _ in range(100):
        _ = input_x.clone().scatter_(dim, index, src)
    _pynative_executor.sync()
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_x.clone().scatter_(dim, index, src)
    _pynative_executor.sync()
    end_time = time.time()
    return end_time - start_time


def scatter_value_forward_perf(input_x, dim, index, value):
    """Get MindSpore scatter_ value forward performance."""
    # Warm-up
    for _ in range(100):
        _ = input_x.clone().scatter_(dim, index, value=value)
    _pynative_executor.sync()
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_x.clone().scatter_(dim, index, value=value)
    _pynative_executor.sync()
    end_time = time.time()
    return end_time - start_time


def scatter_reduce_add_forward_perf(input_x, dim, index, src):
    """Get MindSpore scatter_ reduce=add forward performance."""
    # Warm-up
    for _ in range(100):
        _ = input_x.clone().scatter_(dim, index, src, reduce="add")
    _pynative_executor.sync()
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_x.clone().scatter_(dim, index, src, reduce="add")
    _pynative_executor.sync()
    end_time = time.time()
    return end_time - start_time


def generate_expect_scatter_src_forward_perf(input_x, dim, index, src):
    """Get PyTorch scatter_ src forward performance."""
    # Warm-up
    for _ in range(100):
        _ = input_x.clone().scatter_(dim, index, src)
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_x.clone().scatter_(dim, index, src)
    end_time = time.time()
    return end_time - start_time


def generate_expect_scatter_value_forward_perf(input_x, dim, index, value):
    """Get PyTorch scatter_ value forward performance."""
    # Warm-up
    for _ in range(100):
        _ = input_x.clone().scatter_(dim, index, value)
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_x.clone().scatter_(dim, index, value)
    end_time = time.time()
    return end_time - start_time


def generate_expect_scatter_reduce_add_forward_perf(input_x, dim, index, src):
    """Get PyTorch scatter_ reduce=add forward performance."""
    # Warm-up
    for _ in range(100):
        _ = input_x.clone().scatter_(dim, index, src, reduce="add")
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_x.clone().scatter_(dim, index, src, reduce="add")
    end_time = time.time()
    return end_time - start_time


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_scatter_src_perf(mode):
    """
    Feature: Standard forward performance for scatter_ with src input.
    Description: Test scatter_ op performance with various shapes.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    test_cases = [
        # (shape, dim)
        ((2, 4), 1),
        ((10, 20), 1),
        ((100, 100), 1),
        ((50, 50, 50), 2),
        ((10, 10, 10, 10), 2),
    ]

    for shape, dim in test_cases:
        np.random.seed(0)
        input_data = generate_random_input(shape, np.float32)
        src_data = generate_random_input(shape, np.float32)
        index_data = np.random.randint(0, shape[dim], shape, dtype=np.int64)

        ms_input = ms.Tensor(input_data)
        ms_src = ms.Tensor(src_data)
        ms_index = ms.Tensor(index_data)

        torch_input = torch.from_numpy(input_data)
        torch_src = torch.from_numpy(src_data)
        torch_index = torch.from_numpy(index_data)

        ms_perf = scatter_src_forward_perf(ms_input, dim, ms_index, ms_src)
        expect_perf = generate_expect_scatter_src_forward_perf(
            torch_input, dim, torch_index, torch_src
        )
        print(f"Shape: {shape}, dim: {dim}, MS: {ms_perf:.4f}s, Torch: {expect_perf:.4f}s")
        assert ms_perf - BACKGROUND_NOISE <= expect_perf * 1.1, \
            f"MindSpore performance ({ms_perf}) exceeds Torch baseline ({expect_perf}) by more than 1.1x"


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_scatter_value_perf(mode):
    """
    Feature: Forward performance for scatter_ with scalar value.
    Description: Test scatter_ op performance with scalar value.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    test_cases = [
        # (shape, dim)
        ((2, 4), 1),
        ((10, 20), 1),
        ((100, 100), 1),
        ((50, 50, 50), 2),
    ]

    for shape, dim in test_cases:
        np.random.seed(0)
        input_data = generate_random_input(shape, np.float32)
        index_data = np.random.randint(0, shape[dim], shape, dtype=np.int64)
        value = 2.5

        ms_input = ms.Tensor(input_data)
        ms_index = ms.Tensor(index_data)

        torch_input = torch.from_numpy(input_data)
        torch_index = torch.from_numpy(index_data)

        ms_perf = scatter_value_forward_perf(ms_input, dim, ms_index, value)
        expect_perf = generate_expect_scatter_value_forward_perf(
            torch_input, dim, torch_index, value
        )
        print(f"Shape: {shape}, dim: {dim}, MS: {ms_perf:.4f}s, Torch: {expect_perf:.4f}s")
        assert ms_perf - BACKGROUND_NOISE <= expect_perf * 1.1, \
            f"MindSpore performance ({ms_perf}) exceeds Torch baseline ({expect_perf}) by more than 1.1x"


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_scatter_reduce_add_perf(mode):
    """
    Feature: Forward performance for scatter_ with reduce=add.
    Description: Test scatter_ op performance with reduce add operation.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    test_cases = [
        # (shape, dim)
        ((2, 4), 1),
        ((10, 20), 1),
        ((100, 100), 1),
    ]

    for shape, dim in test_cases:
        np.random.seed(0)
        input_data = generate_random_input(shape, np.float32)
        src_data = generate_random_input(shape, np.float32)
        index_data = np.random.randint(0, shape[dim], shape, dtype=np.int64)

        ms_input = ms.Tensor(input_data)
        ms_src = ms.Tensor(src_data)
        ms_index = ms.Tensor(index_data)

        torch_input = torch.from_numpy(input_data)
        torch_src = torch.from_numpy(src_data)
        torch_index = torch.from_numpy(index_data)

        ms_perf = scatter_reduce_add_forward_perf(ms_input, dim, ms_index, ms_src)
        expect_perf = generate_expect_scatter_reduce_add_forward_perf(
            torch_input, dim, torch_index, torch_src
        )
        print(f"Shape: {shape}, dim: {dim}, MS: {ms_perf:.4f}s, Torch: {expect_perf:.4f}s")
        assert ms_perf - BACKGROUND_NOISE <= expect_perf * 1.1, \
            f"MindSpore performance ({ms_perf}) exceeds Torch baseline ({expect_perf}) by more than 1.1x"


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_scatter_1d_perf(mode):
    """
    Feature: 1D tensor scatter performance.
    Description: Test scatter_ op performance on 1D tensors.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    test_cases = [
        # (shape, dim)
        ((10,), 0),
        ((100,), 0),
        ((1000,), 0),
    ]

    for shape, dim in test_cases:
        np.random.seed(0)
        input_data = generate_random_input(shape, np.float32)
        src_data = generate_random_input(shape, np.float32)
        index_data = np.random.randint(0, shape[dim], shape, dtype=np.int64)

        ms_input = ms.Tensor(input_data)
        ms_src = ms.Tensor(src_data)
        ms_index = ms.Tensor(index_data)

        torch_input = torch.from_numpy(input_data)
        torch_src = torch.from_numpy(src_data)
        torch_index = torch.from_numpy(index_data)

        ms_perf = scatter_src_forward_perf(ms_input, dim, ms_index, ms_src)
        expect_perf = generate_expect_scatter_src_forward_perf(
            torch_input, dim, torch_index, torch_src
        )
        print(f"Shape: {shape}, dim: {dim}, MS: {ms_perf:.4f}s, Torch: {expect_perf:.4f}s")
        assert ms_perf - BACKGROUND_NOISE <= expect_perf * 1.1, \
            f"MindSpore performance ({ms_perf}) exceeds Torch baseline ({expect_perf}) by more than 1.1x"


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_scatter_large_perf(mode):
    """
    Feature: Large tensor scatter performance.
    Description: Test scatter_ op performance on large tensors.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    test_cases = [
        # (shape, dim)
        ((1000, 1000), 1),
        ((500, 500, 4), 2),
    ]

    for shape, dim in test_cases:
        np.random.seed(0)
        input_data = generate_random_input(shape, np.float32)
        src_data = generate_random_input(shape, np.float32)
        index_data = np.random.randint(0, shape[dim], shape, dtype=np.int64)

        ms_input = ms.Tensor(input_data)
        ms_src = ms.Tensor(src_data)
        ms_index = ms.Tensor(index_data)

        torch_input = torch.from_numpy(input_data)
        torch_src = torch.from_numpy(src_data)
        torch_index = torch.from_numpy(index_data)

        ms_perf = scatter_src_forward_perf(ms_input, dim, ms_index, ms_src)
        expect_perf = generate_expect_scatter_src_forward_perf(
            torch_input, dim, torch_index, torch_src
        )
        print(f"Shape: {shape}, dim: {dim}, MS: {ms_perf:.4f}s, Torch: {expect_perf:.4f}s")
        assert ms_perf - BACKGROUND_NOISE <= expect_perf * 1.1, \
            f"MindSpore performance ({ms_perf}) exceeds Torch baseline ({expect_perf}) by more than 1.1x"
