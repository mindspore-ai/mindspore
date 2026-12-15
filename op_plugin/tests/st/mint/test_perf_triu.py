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
"""triu op performance test case."""

import time

import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor

from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def triu_forward_perf(x, diagonal, loops=1000):
    """Get MindSpore triu forward performance."""
    for _ in range(loops):
        _ = mint.triu(x, diagonal=diagonal)
    _pynative_executor.sync()

    start = time.time()
    for _ in range(loops):
        _ = mint.triu(x, diagonal=diagonal)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def generate_expect_forward_perf(x, diagonal, loops=1000):
    """Get PyTorch triu forward performance."""
    for _ in range(loops):
        _ = torch.triu(x, diagonal=diagonal)

    start = time.time()
    for _ in range(loops):
        _ = torch.triu(x, diagonal=diagonal)
    end = time.time()
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('shape,diagonal', [((512, 512), 0), ((128, 256, 256), 1)])
def test_perf_triu_forward(mode, shape, diagonal):
    """
    Feature: triu forward performance.
    Description: benchmark MindSpore and PyTorch triu forward on representative shapes.
    Expectation: MindSpore forward time stays within 1.1x of PyTorch after background noise deduction.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")

    x = generate_random_input(shape, np.float32)
    ms_x = ms.Tensor(x)
    torch_x = torch.tensor(x)

    expect = torch.triu(torch_x, diagonal=diagonal)
    output = mint.triu(ms_x, diagonal=diagonal)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)

    ms_perf = triu_forward_perf(ms_x, diagonal)
    expect_perf = generate_expect_forward_perf(torch_x, diagonal)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
