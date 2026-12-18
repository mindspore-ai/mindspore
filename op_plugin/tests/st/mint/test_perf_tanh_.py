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
""" tanh_ op performance test case """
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
    return np.random.uniform(-5, 5, shape).astype(dtype)


def tanh__forward_perf(input_tensor):
    """Get MindSpore tanh_ forward performance."""
    # Warm-up
    for _ in range(100):
        _ = input_tensor * 1
        _ = input_tensor.clone().tanh_()
    _pynative_executor.sync()
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_tensor.clone().tanh_()
    _pynative_executor.sync()
    end_time = time.time()
    return end_time - start_time


def generate_expect_tanh__forward_perf(input_tensor):
    """Get PyTorch tanh_ forward performance."""
    # Warm-up
    for _ in range(100):
        _ = input_tensor.clone().tanh_()
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_tensor.clone().tanh_()
    end_time = time.time()
    return end_time - start_time


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_tanh__perf(mode):
    """
    Feature: Standard forward performance for tanh_.
    Description: Test tanh_ op performance with various shapes.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    test_cases = [
        # shape
        (2, 3),
        (10, 20),
        (100, 100),
        (50, 50, 50),
        (10, 10, 10, 10),
    ]

    for shape in test_cases:
        np.random.seed(0)
        input_data = generate_random_input(shape, np.float32)
        ms_tensor = ms.Tensor(input_data)
        torch_tensor = torch.from_numpy(input_data)

        ms_perf = tanh__forward_perf(ms_tensor)
        expect_perf = generate_expect_tanh__forward_perf(torch_tensor)
        print(f"Shape: {shape}, MS: {ms_perf:.4f}s, Torch: {expect_perf:.4f}s")
        assert ms_perf - BACKGROUND_NOISE <= expect_perf * 1.1, \
            f"MindSpore performance ({ms_perf}) exceeds Torch baseline ({expect_perf}) by more than 1.1x"


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_tanh__1d_perf(mode):
    """
    Feature: 1D tensor tanh_ performance.
    Description: Test tanh_ op performance on 1D tensors.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    test_cases = [
        # shape
        (10,),
        (100,),
        (1000,),
    ]

    for shape in test_cases:
        np.random.seed(0)
        input_data = generate_random_input(shape, np.float32)
        ms_tensor = ms.Tensor(input_data)
        torch_tensor = torch.from_numpy(input_data)

        ms_perf = tanh__forward_perf(ms_tensor)
        expect_perf = generate_expect_tanh__forward_perf(torch_tensor)
        print(f"Shape: {shape}, MS: {ms_perf:.4f}s, Torch: {expect_perf:.4f}s")
        assert ms_perf - BACKGROUND_NOISE <= expect_perf * 1.1, \
            f"MindSpore performance ({ms_perf}) exceeds Torch baseline ({expect_perf}) by more than 1.1x"


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_tanh__large_perf(mode):
    """
    Feature: Large tensor tanh_ performance.
    Description: Test tanh_ op performance on large tensors.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    test_cases = [
        # shape
        (1000, 1000),
        (500, 500, 4),
        (100, 100, 100, 10),
    ]

    for shape in test_cases:
        np.random.seed(0)
        input_data = generate_random_input(shape, np.float32)
        ms_tensor = ms.Tensor(input_data)
        torch_tensor = torch.from_numpy(input_data)

        ms_perf = tanh__forward_perf(ms_tensor)
        expect_perf = generate_expect_tanh__forward_perf(torch_tensor)
        print(f"Shape: {shape}, MS: {ms_perf:.4f}s, Torch: {expect_perf:.4f}s")
        assert ms_perf - BACKGROUND_NOISE <= expect_perf * 1.1, \
            f"MindSpore performance ({ms_perf}) exceeds Torch baseline ({expect_perf}) by more than 1.1x"


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_tanh__dtype_fp16_perf(mode):
    """
    Feature: Float16 tensor tanh_ performance.
    Description: Test tanh_ op performance with float16.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    test_cases = [
        # shape
        (100, 100),
        (50, 50, 50),
    ]

    for shape in test_cases:
        np.random.seed(0)
        input_data = generate_random_input(shape, np.float32)
        ms_tensor = ms.Tensor(input_data, dtype=ms.float16)
        torch_tensor = torch.from_numpy(input_data).to(torch.float16)

        ms_perf = tanh__forward_perf(ms_tensor)
        expect_perf = generate_expect_tanh__forward_perf(torch_tensor)
        print(f"Shape: {shape}, MS: {ms_perf:.4f}s, Torch: {expect_perf:.4f}s")
        assert ms_perf - BACKGROUND_NOISE <= expect_perf * 1.1, \
            f"MindSpore performance ({ms_perf}) exceeds Torch baseline ({expect_perf}) by more than 1.1x"


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_tanh__dtype_fp64_perf(mode):
    """
    Feature: Float64 tensor tanh_ performance.
    Description: Test tanh_ op performance with float64.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    test_cases = [
        # shape
        (100, 100),
        (50, 50, 50),
    ]

    for shape in test_cases:
        np.random.seed(0)
        input_data = generate_random_input(shape, np.float64)
        ms_tensor = ms.Tensor(input_data, dtype=ms.float64)
        torch_tensor = torch.from_numpy(input_data).to(torch.float64)

        ms_perf = tanh__forward_perf(ms_tensor)
        expect_perf = generate_expect_tanh__forward_perf(torch_tensor)
        print(f"Shape: {shape}, MS: {ms_perf:.4f}s, Torch: {expect_perf:.4f}s")
        assert ms_perf - BACKGROUND_NOISE <= expect_perf * 1.1, \
            f"MindSpore performance ({ms_perf}) exceeds Torch baseline ({expect_perf}) by more than 1.1x"
