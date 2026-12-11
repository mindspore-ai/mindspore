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
""" pad op performance test case """

import time
import numpy as np
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import pytest


def pad_forward_perf(input_tensor, pad, mode_str):
    """
    Get MindSpore pad forward performance.
    """
    # Warm-up
    for _ in range(1000):
        _ = mint.nn.functional.pad(input_tensor, pad, mode_str)

    _pynative_executor.sync()
    start_time = time.time()

    # Performance test
    for _ in range(1000):
        _ = mint.nn.functional.pad(input_tensor, pad, mode_str)

    _pynative_executor.sync()
    end_time = time.time()

    return end_time - start_time


def generate_expect_pad_forward_perf(input_tensor, pad, mode_str):
    """
    Get PyTorch pad forward performance.
    """
    # Warm-up
    for _ in range(1000):
        _ = torch.nn.functional.pad(input_tensor, pad, mode_str)

    start_time = time.time()

    # Performance test
    for _ in range(1000):
        _ = torch.nn.functional.pad(input_tensor, pad, mode_str)

    end_time = time.time()

    return end_time - start_time


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
@pytest.mark.parametrize("pad,mode_str", [
    ((1, 1), "reflect"),
    ((1, 1), "replicate"),
    ((1, 1, 1, 1), "reflect"),
    ((1, 1, 1, 1), "replicate"),
    ((1, 1, 1, 1, 1, 1), "reflect"),
    ((1, 1, 1, 1, 1, 1), "replicate"),
])
def test_pad_perf(mode, pad, mode_str):
    """
    Feature: standard forward performance for pad.
    Description: test reflection and replication pad performance.
    Expectation: performance comparable to PyTorch.
    """
    del mode

    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    np.random.seed(0)

    if len(pad) == 2:
        input_shape = (4, 64, 112)
    elif len(pad) == 4:
        input_shape = (4, 64, 112, 112)
    else:
        input_shape = (2, 32, 56, 56, 56)

    input_np = np.random.randn(*input_shape).astype(np.float32)

    torch_input = torch.from_numpy(input_np)
    ms_input = ms.Tensor(input_np)

    ms_perf = pad_forward_perf(ms_input, pad, mode_str)
    expect_perf = generate_expect_pad_forward_perf(
        torch_input, pad, mode_str)

    assert np.less(ms_perf - BACKGROUND_NOISE,
                   expect_perf * 1.1).all()
