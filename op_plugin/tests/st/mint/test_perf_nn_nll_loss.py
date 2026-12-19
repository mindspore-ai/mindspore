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
"""Performance test for nllloss operator"""
import time
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    """Generate random input data for testing"""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_labels(shape, num_classes):
    """Generate random labels within valid range"""
    return np.random.randint(0, num_classes, shape).astype(np.int32)


def nllloss_forward_perf(input_tensor, target):
    """Get MindSpore nllloss forward performance"""
    for _ in range(1000):
        _ = mint.nn.functional.nll_loss(input_tensor, target)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = mint.nn.functional.nll_loss(input_tensor, target)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore nllloss e2e time: {end - start:.6f}s")
    return end - start


def generate_expect_forward_perf(input_tensor, target):
    """Get PyTorch nllloss forward performance"""
    print(f"================shape: {input_tensor.shape}")

    for _ in range(1000):
        _ = torch.nn.functional.nll_loss(input_tensor, target.to(torch.int64))

    start = time.time()
    for _ in range(1000):
        _ = torch.nn.functional.nll_loss(input_tensor, target.to(torch.int64))
    end = time.time()

    print(f"Torch nllloss e2e time: {end - start:.6f}s")
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('shape', [
    (10, 100),
    (100, 1000),
    (1000, 500),
])
def test_nllloss_perf(mode, shape):
    """
    Feature: nllloss forward performance.
    Description: test nllloss op performance between MindSpore and PyTorch.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    ms.set_device("CPU")
    del mode

    input_np = generate_random_input(shape, np.float32)
    target_np = generate_labels((shape[0],), shape[1])

    ms_perf = nllloss_forward_perf(ms.Tensor(input_np), ms.Tensor(target_np))
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), torch.tensor(target_np))

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1), \
        f"MS time {ms_perf} is too slow compared to torch time {expect_perf}"
