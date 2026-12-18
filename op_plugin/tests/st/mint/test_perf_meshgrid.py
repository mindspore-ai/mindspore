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
""" meshgrid op performance test case """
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
    return np.random.randn(*shape).astype(dtype)


def meshgrid_forward_perf(tensors):
    """get ms op forward performance"""
    op = mint.meshgrid
    print("================shapes: ", [t.shape for t in tensors])

    for _ in range(1000):
        output = op(*tensors, indexing='ij')

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(*tensors, indexing='ij')
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(tensors):
    """get torch op forward performance"""
    op = torch.meshgrid
    print("================shapes: ", [t.shape for t in tensors])

    for _ in range(1000):
        output = op(*tensors, indexing='ij')

    start = time.time()
    for _ in range(1000):
        output = op(*tensors, indexing='ij')
    end = time.time()

    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_meshgrid_perf(mode):
    """
    Feature: standard forward performance.
    Description: test meshgrid op performance.
    Expectation: expect performance OK.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    shape_x = (512,)
    shape_y = (512,)
    shape_z = (512,)

    input_x = generate_random_input(shape_x, np.float32)
    input_y = generate_random_input(shape_y, np.float32)
    input_z = generate_random_input(shape_z, np.float32)

    ms_tensors = [ms.Tensor(input_x), ms.Tensor(input_y), ms.Tensor(input_z)]
    pt_tensors = [torch.Tensor(input_x), torch.Tensor(input_y), torch.Tensor(input_z)]

    ms_perf = meshgrid_forward_perf(ms_tensors)
    expect_perf = generate_expect_forward_perf(pt_tensors)

    # Performance threshold checklist check: ms_perf <= expect_perf * 1.1 + BACKGROUND_NOISE
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
