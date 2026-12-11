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
""" binary_cross_entropy op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import numpy as np
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import pytest


def binary_cross_entropy_forward_perf(input_tensor, target, weight=None, reduction="mean"):
    """Get MindSpore binary_cross_entropy forward performance."""
    # Warm-up
    for _ in range(1000):
        _ = mint.nn.functional.binary_cross_entropy(input_tensor, target, weight, reduction)

    _pynative_executor.sync()
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = mint.nn.functional.binary_cross_entropy(input_tensor, target, weight, reduction)
    _pynative_executor.sync()
    end_time = time.time()

    return end_time - start_time


def generate_expect_binary_cross_entropy_forward_perf(input_np, target_np, weight_np=None, reduction="mean"):
    """Get PyTorch binary_cross_entropy forward performance."""
    input_t = torch.tensor(input_np, dtype=torch.float32)
    target_t = torch.tensor(target_np, dtype=torch.float32)
    weight_t = torch.tensor(weight_np, dtype=torch.float32) if weight_np is not None else None

    # Warm-up
    for _ in range(1000):
        _ = torch.nn.functional.binary_cross_entropy(input_t, target_t, weight_t, reduction=reduction)

    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = torch.nn.functional.binary_cross_entropy(input_t, target_t, weight_t, reduction=reduction)
    end_time = time.time()

    return end_time - start_time


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_binary_cross_entropy_perf(mode):
    """
    Feature: standard forward performance for binary_cross_entropy.
    Description: test binary_cross_entropy op performance.
    Expectation: expect performance OK.
    """
    del mode

    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Generate random input and target for performance test
    np.random.seed(0)
    input_np = np.random.rand(1024, 1024).astype(np.float32)
    target_np = np.random.rand(1024, 1024).astype(np.float32)

    ms_input = ms.Tensor(input_np, dtype=ms.float32)
    ms_target = ms.Tensor(target_np, dtype=ms.float32)

    ms_perf = binary_cross_entropy_forward_perf(ms_input, ms_target)
    expect_perf = generate_expect_binary_cross_entropy_forward_perf(input_np, target_np)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
