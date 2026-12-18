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
"""PixelShuffle op performance test case"""
# pylint: disable=not-callable
import time
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE


WARMUP = 200
LOOPS = 500


def generate_random_input(shape, dtype):
    """Generate random input data for testing."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def ms_forward_perf(input_x, upscale_factor):
    """Get MindSpore pixel shuffle forward performance."""
    ms_input = ms.Tensor(input_x)
    for _ in range(WARMUP):
        _ = mint.nn.functional.pixel_shuffle(ms_input, upscale_factor)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(LOOPS):
        _ = mint.nn.functional.pixel_shuffle(ms_input, upscale_factor)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def torch_forward_perf(input_x, upscale_factor):
    """Get torch pixel shuffle forward performance."""
    torch_input = torch.tensor(input_x)
    for _ in range(WARMUP):
        _ = torch.nn.functional.pixel_shuffle(torch_input, upscale_factor)

    start = time.time()
    for _ in range(LOOPS):
        _ = torch.nn.functional.pixel_shuffle(torch_input, upscale_factor)
    end = time.time()
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('shape,upscale_factor', [
    ((1, 4, 16, 16), 2),
    ((4, 9, 8, 8), 3),
    ((16, 36, 4, 4), 6),
])
def test_perf_pixel_shuffle_forward(shape, upscale_factor):
    """
    Feature: PixelShuffle performance test.
    Description: Compare forward performance with torch under valid shapes.
    Expectation: MindSpore e2e time (minus background noise) <= 1.1x torch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    input_x = generate_random_input(shape, np.float32)

    ms_time = ms_forward_perf(input_x, upscale_factor)
    torch_time = torch_forward_perf(input_x, upscale_factor)

    assert np.less(ms_time - BACKGROUND_NOISE, torch_time * 1.1).all()
