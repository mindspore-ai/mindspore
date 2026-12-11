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
"""amin op performance test case"""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613

import time
import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor

from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def amin_forward_perf(x, dim, keepdim, loop):
    """Get MindSpore amin forward performance (e2e)."""
    op = mint.amin
    for _ in range(loop):
        _ = op(x, dim=dim, keepdim=keepdim)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(loop):
        _ = op(x, dim=dim, keepdim=keepdim)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def generate_expect_forward_perf(x, dim, keepdim, loop):
    """Get PyTorch amin forward performance (e2e) as reference."""
    op = torch.amin
    for _ in range(loop):
        _ = op(x, dim=dim, keepdim=keepdim)

    start = time.time()
    for _ in range(loop):
        _ = op(x, dim=dim, keepdim=keepdim)
    end = time.time()
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_amin_perf(mode):
    """
    Feature: amin forward performance.
    Description: compare MindSpore mint.amin and torch.amin performance.
    Expectation: MindSpore time (after deducting BACKGROUND_NOISE) <= torch * 1.1.
    """
    ms.set_device("CPU")
    shape = (256, 256, 256)
    x_np = generate_random_input(shape, np.float32)
    dim = 1
    keepdim = False
    loop = 50

    ms_perf = amin_forward_perf(ms.Tensor(x_np), dim, keepdim, loop)
    expect_perf = generate_expect_forward_perf(torch.tensor(x_np), dim, keepdim, loop)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
