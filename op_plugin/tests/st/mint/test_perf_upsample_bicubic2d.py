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
""" upsample_bicubic2d op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import numpy as np
import pytest


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def upsample_bicubic2d_forward_perf(input_tensor, output_size, scales,
                                    align_corners):
    """get ms op forward performance"""
    for _ in range(1000):
        _ = mint.nn.functional.interpolate(
            input_tensor, size=output_size, mode='bicubic',
            align_corners=align_corners)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = mint.nn.functional.interpolate(
            input_tensor, size=output_size, mode='bicubic',
            align_corners=align_corners)
    _pynative_executor.sync()
    end = time.time()

    print("MindSpore interpolate(bicubic) e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input_tensor, output_size, scales,
                                 align_corners):
    """get torch op forward performance"""
    print("================shape: ", input_tensor.shape)

    for _ in range(1000):
        _ = torch.nn.functional.interpolate(
            input_tensor, size=output_size, mode='bicubic',
            align_corners=align_corners)

    start = time.time()
    for _ in range(1000):
        _ = torch.nn.functional.interpolate(
            input_tensor, size=output_size, mode='bicubic',
            align_corners=align_corners)
    end = time.time()

    print("Torch interpolate(bicubic) e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_upsample_bicubic2d_perf(mode):
    """
    Feature: upsample_bicubic2d forward performance.
    Description: test upsample_bicubic2d op performance between MindSpore
                 and PyTorch.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (4, 3, 32, 32)
    output_size = (64, 64)
    scales = None
    align_corners = False

    input_np = generate_random_input(shape, np.float32)
    ms_perf = upsample_bicubic2d_forward_perf(
        ms.Tensor(input_np), output_size, scales, align_corners)
    expect_perf = generate_expect_forward_perf(
        torch.Tensor(input_np), output_size, scales, align_corners)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
