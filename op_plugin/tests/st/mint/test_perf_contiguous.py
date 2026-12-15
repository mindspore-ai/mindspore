#!/usr/bin/env python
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
"""contiguous op performance test case"""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from mindspore.ops.auto_generate import contiguous
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import numpy as np
import pytest


def generate_random_input(shape, dtype):
    """Generate random input data for performance test"""
    return np.random.randn(*shape).astype(dtype)


def contiguous_forward_perf(input_tensor):
    """Get MindSpore Tensor.contiguous forward performance"""
    def op(x):
        """Helper function."""
        return contiguous(x)

    print("================shape: ", input_tensor.shape)
    for _ in range(1000):
        _ = op(input_tensor)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = op(input_tensor)
    _pynative_executor.sync()
    end = time.time()
    print("MindSpore Tensor.contiguous e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input_tensor):
    """Get PyTorch Tensor.contiguous forward performance"""
    def op(x):
        """Helper function."""
        return x.contiguous()

    print("================shape: ", input_tensor.shape)
    for _ in range(1000):
        _ = op(input_tensor)
    start = time.time()
    for _ in range(1000):
        _ = op(input_tensor)
    end = time.time()
    print("Torch Tensor.contiguous e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_contiguous_perf(mode):
    """
    Feature: contiguous forward performance.
    Description: test Tensor.contiguous performance between MindSpore and
    PyTorch.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    assert mode == 'pynative'
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    shape = (10, 10, 10, 10, 10, 10)
    input_data = generate_random_input(shape, np.float32)
    torch_base = torch.tensor(input_data)
    pt_non_contiguous = torch_base.transpose(0, 1)
    assert not pt_non_contiguous.is_contiguous()

    ms_base = ms.Tensor(input_data)
    ms_non_contiguous = mint.transpose(ms_base, 0, 1)
    assert not ms_non_contiguous.is_contiguous()

    ms_perf = contiguous_forward_perf(ms_non_contiguous)
    expect_perf = generate_expect_forward_perf(pt_non_contiguous)
    assert np.less(ms_perf - BACKGROUND_NOISE,
                   expect_perf * 1.1).all()
