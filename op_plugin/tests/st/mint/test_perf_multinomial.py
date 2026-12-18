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
"""multinomial op performance test case"""
import time
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE


LOOPS = 500
WARMUP = 200


def generate_random_input(shape, dtype):
    """Generate random valid probability input."""
    return np.random.uniform(0.1, 2.0, shape).astype(dtype)


def multinomial_forward_perf(input_tensor, num_samples, replacement):
    """Get MindSpore multinomial forward performance."""
    for _ in range(WARMUP):
        _ = mint.multinomial(input_tensor, num_samples=num_samples, replacement=replacement)

    _pynative_executor.sync()
    start_time = time.time()
    for _ in range(LOOPS):
        _ = mint.multinomial(input_tensor, num_samples=num_samples, replacement=replacement)
    _pynative_executor.sync()
    end_time = time.time()
    return end_time - start_time


def torch_multinomial_forward_perf(input_tensor, num_samples, replacement):
    """Get torch multinomial forward performance."""
    for _ in range(WARMUP):
        _ = torch.multinomial(input_tensor, num_samples=num_samples, replacement=replacement)

    start_time = time.time()
    for _ in range(LOOPS):
        _ = torch.multinomial(input_tensor, num_samples=num_samples, replacement=replacement)
    end_time = time.time()
    return end_time - start_time


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize("shape,num_samples,replacement", [
    ((1000,), 500, True),
    ((2048,), 256, False),
    ((128, 256), 64, True),
])
def test_perf_multinomial_forward(shape, num_samples, replacement):
    """
    Feature: Forward performance.
    Description: Compare MindSpore and torch multinomial forward performance.
    Expectation: MindSpore e2e time (minus noise) is within 1.1x torch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    input_np = generate_random_input(shape, np.float32)
    ms_perf = multinomial_forward_perf(ms.Tensor(input_np), num_samples, replacement)
    torch_perf = torch_multinomial_forward_perf(torch.tensor(input_np), num_samples, replacement)

    assert np.less(ms_perf - BACKGROUND_NOISE, torch_perf * 1.1).all()
