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
""" repeat op performance test case """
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


def repeat_forward_perf(input_tensor, repeats):
    """Get MindSpore repeat forward performance."""
    # Warm-up
    for _ in range(100):
        _ = input_tensor.repeat(*tuple(repeats))
    _pynative_executor.sync()
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_tensor.repeat(*tuple(repeats))
    _pynative_executor.sync()
    end_time = time.time()
    return end_time - start_time


def repeat_forward_sequence_perf(input_tensor, repeats):
    """Get MindSpore repeat forward performance with sequence input."""
    # Warm-up
    for _ in range(100):
        _ = input_tensor.repeat(repeats)
    _pynative_executor.sync()
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_tensor.repeat(repeats)
    _pynative_executor.sync()
    end_time = time.time()
    return end_time - start_time


def generate_expect_repeat_forward_perf(input_tensor, repeats):
    """Get PyTorch repeat forward performance."""
    # Warm-up
    for _ in range(100):
        _ = input_tensor.repeat(*tuple(repeats))
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_tensor.repeat(*tuple(repeats))
    end_time = time.time()
    return end_time - start_time


def generate_expect_repeat_sequence_forward_perf(input_tensor, repeats):
    """Get PyTorch repeat forward performance with sequence input."""
    # Warm-up
    for _ in range(100):
        _ = input_tensor.repeat(repeats)
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_tensor.repeat(repeats)
    end_time = time.time()
    return end_time - start_time


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_repeat_perf(mode):
    """
    Feature: Standard forward performance for repeat.
    Description: Test repeat op performance with various shapes.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    test_cases = [
        # (shape, repeats)
        ((2, 3), (2, 1)),
        ((10, 20), (3, 2)),
        ((100, 100), (2, 2)),
        ((50, 50, 50), (2, 1, 1)),
        ((10, 10, 10, 10), (1, 2, 1, 1)),
    ]

    for shape, repeats in test_cases:
        np.random.seed(0)
        input_data = generate_random_input(shape, np.float32)
        ms_tensor = ms.Tensor(input_data)
        torch_tensor = torch.from_numpy(input_data)

        ms_perf = repeat_forward_perf(ms_tensor, repeats)
        expect_perf = generate_expect_repeat_forward_perf(torch_tensor, repeats)
        print(f"Shape: {shape}, repeats: {repeats}, MS: {ms_perf:.4f}s, Torch: {expect_perf:.4f}s")
        assert ms_perf - BACKGROUND_NOISE <= expect_perf * 1.1, \
            f"MindSpore performance ({ms_perf}) exceeds Torch baseline ({expect_perf}) by more than 1.1x"


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_repeat_sequence_perf(mode):
    """
    Feature: Sequence overload forward performance for repeat.
    Description: Test repeat op performance with sequence/list repeats input.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    test_cases = [
        # (shape, repeats as list)
        ((2, 3), [2, 1]),
        ((10, 20), [3, 2]),
        ((100, 100), [2, 2]),
    ]

    for shape, repeats in test_cases:
        np.random.seed(0)
        input_data = generate_random_input(shape, np.float32)
        ms_tensor = ms.Tensor(input_data)
        torch_tensor = torch.from_numpy(input_data)

        ms_perf = repeat_forward_sequence_perf(ms_tensor, repeats)
        expect_perf = generate_expect_repeat_sequence_forward_perf(torch_tensor, repeats)
        print(f"Shape: {shape}, repeats: {repeats}, MS: {ms_perf:.4f}s, Torch: {expect_perf:.4f}s")
        assert ms_perf - BACKGROUND_NOISE <= expect_perf * 1.1, \
            f"MindSpore performance ({ms_perf}) exceeds Torch baseline ({expect_perf}) by more than 1.1x"


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_repeat_1d_perf(mode):
    """
    Feature: 1D tensor repeat performance.
    Description: Test repeat op performance on 1D tensors.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    test_cases = [
        # (shape, repeats) - 1D case
        ((10,), (3,)),
        ((100,), (5,)),
        ((1000,), (2,)),
    ]

    for shape, repeats in test_cases:
        np.random.seed(0)
        input_data = generate_random_input(shape, np.float32)
        ms_tensor = ms.Tensor(input_data)
        torch_tensor = torch.from_numpy(input_data)

        ms_perf = repeat_forward_perf(ms_tensor, repeats)
        expect_perf = generate_expect_repeat_forward_perf(torch_tensor, repeats)
        print(f"Shape: {shape}, repeats: {repeats}, MS: {ms_perf:.4f}s, Torch: {expect_perf:.4f}s")
        assert ms_perf - BACKGROUND_NOISE <= expect_perf * 1.1, \
            f"MindSpore performance ({ms_perf}) exceeds Torch baseline ({expect_perf}) by more than 1.1x"


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_repeat_large_perf(mode):
    """
    Feature: Large tensor repeat performance.
    Description: Test repeat op performance on large tensors.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    test_cases = [
        # (shape, repeats)
        ((1000, 1000), (2, 2)),
        ((500, 500, 4), (2, 1, 1)),
    ]

    for shape, repeats in test_cases:
        np.random.seed(0)
        input_data = generate_random_input(shape, np.float32)
        ms_tensor = ms.Tensor(input_data)
        torch_tensor = torch.from_numpy(input_data)

        ms_perf = repeat_forward_perf(ms_tensor, repeats)
        expect_perf = generate_expect_repeat_forward_perf(torch_tensor, repeats)
        print(f"Shape: {shape}, repeats: {repeats}, MS: {ms_perf:.4f}s, Torch: {expect_perf:.4f}s")
        assert ms_perf - BACKGROUND_NOISE <= expect_perf * 1.1, \
            f"MindSpore performance ({ms_perf}) exceeds Torch baseline ({expect_perf}) by more than 1.1x"
