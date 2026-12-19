#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
""" baddbmm op performance test case """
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


def baddbmm_forward_perf(input_shape, batch1_shape, batch2_shape, beta=1.0, alpha=1.0):
    """Get MindSpore baddbmm forward performance."""
    # Generate test data
    input_tensor = np.random.rand(*input_shape).astype(np.float32)
    batch1 = np.random.rand(*batch1_shape).astype(np.float32)
    batch2 = np.random.rand(*batch2_shape).astype(np.float32)

    ms_input, ms_batch1, ms_batch2 = ms.tensor(input_tensor), ms.tensor(batch1), ms.tensor(batch2)

    # Warm-up
    for _ in range(100):
        _ = mint.baddbmm(ms_input, ms_batch1, ms_batch2, beta=beta, alpha=alpha)

    _pynative_executor.sync()
    start_time = time.time()
    # Performance test
    for _ in range(100):
        _ = mint.baddbmm(ms_input, ms_batch1, ms_batch2, beta=beta, alpha=alpha)
    _pynative_executor.sync()
    end_time = time.time()

    return end_time - start_time


def generate_expect_baddbmm_forward_perf(input_shape, batch1_shape, batch2_shape, beta=1.0, alpha=1.0):
    """Get PyTorch baddbmm forward performance."""
    # Generate test data
    input_tensor = np.random.rand(*input_shape).astype(np.float32)
    batch1 = np.random.rand(*batch1_shape).astype(np.float32)
    batch2 = np.random.rand(*batch2_shape).astype(np.float32)

    pt_input, pt_batch1, pt_batch2 = torch.tensor(input_tensor), torch.tensor(batch1), torch.tensor(batch2)

    # Warm-up
    for _ in range(100):
        _ = torch.baddbmm(pt_input, pt_batch1, pt_batch2, beta=beta, alpha=alpha)

    start_time = time.time()
    # Performance test
    for _ in range(100):
        _ = torch.baddbmm(pt_input, pt_batch1, pt_batch2, beta=beta, alpha=alpha)
    end_time = time.time()

    return end_time - start_time


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
@pytest.mark.parametrize("input_shape,batch1_shape,batch2_shape,beta,alpha", [
    ((2, 3, 5), (2, 3, 4), (2, 4, 5), 1.0, 1.0),  # Basic case
    ((10, 20, 30), (10, 20, 15), (10, 15, 30), 2.0, 0.5),  # Larger tensors with custom params
    ((1, 100, 100), (1, 100, 50), (1, 50, 100), 1.0, 1.0),  # Single batch large tensors
])
def test_baddbmm_perf(mode, input_shape, batch1_shape, batch2_shape, beta, alpha):
    """
    Feature: standard forward performance for baddbmm.
    Description: test baddbmm op performance.
    Expectation: expect performance OK.
    """
    del mode

    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    ms_perf = baddbmm_forward_perf(input_shape, batch1_shape, batch2_shape, beta, alpha)
    expect_perf = generate_expect_baddbmm_forward_perf(input_shape, batch1_shape, batch2_shape, beta, alpha)

    # Allow 10% performance difference tolerance
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
