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
"""Tensor.random_ inplace op performance test case."""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613

import time
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark


def generate_random_input(shape, dtype=np.float32):
    return np.random.uniform(-10, 10, shape).astype(dtype)


def ms_random_inplace_perf(ms_x, from_, to, n_iters=1000):
    """Get MindSpore Tensor.random_ forward performance."""
    for _ in range(n_iters):
        _ = ms_x.random_(from_, to)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(n_iters):
        _ = ms_x.random_(from_, to)
    _pynative_executor.sync()
    return time.time() - start


def torch_random_inplace_perf(pt_x, from_, to, n_iters=1000):
    """Get PyTorch tensor.random_ forward performance."""
    for _ in range(n_iters):
        _ = pt_x.random_(from_, to)
    start = time.time()
    for _ in range(n_iters):
        _ = pt_x.random_(from_, to)
    return time.time() - start


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_random_inplace_perf_forward(mode):
    """
    Feature: Tensor.random_ forward performance.
    Description: MindSpore forward E2E time minus BACKGROUND_NOISE <= 1.1x pytorch_cpu.
    Expectation: Performance within 110% of PyTorch.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    np.random.seed(0)
    shape = (256, 256)
    from_ = 0
    to = 1000
    x_np = generate_random_input(shape)
    ms_x = ms.Tensor(x_np.copy(), dtype=ms.float32)
    pt_x = torch.tensor(x_np.copy(), dtype=torch.float32)
    ms_perf = ms_random_inplace_perf(ms_x, from_, to)
    torch_perf = torch_random_inplace_perf(pt_x, from_, to)
    assert (ms_perf - BACKGROUND_NOISE) <= torch_perf * 1.1
