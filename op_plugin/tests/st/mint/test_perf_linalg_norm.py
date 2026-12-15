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
""" linalg.norm op performance test case """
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


def linalg_norm_forward_perf(x, ord_val, dim, keepdim):
    """Get MindSpore linalg.norm forward performance."""
    for _ in range(1000):
        _ = mint.linalg.norm(x, ord=ord_val, dim=dim, keepdim=keepdim)

    _pynative_executor.sync()
    start_time = time.time()
    for _ in range(1000):
        _ = mint.linalg.norm(x, ord=ord_val, dim=dim, keepdim=keepdim)
    _pynative_executor.sync()
    end_time = time.time()

    return end_time - start_time


def generate_expect_linalg_norm_forward_perf(x, ord_val, dim, keepdim):
    """Get PyTorch linalg.norm forward performance."""
    for _ in range(1000):
        _ = torch.linalg.norm(x, ord=ord_val, dim=dim, keepdim=keepdim)

    start_time = time.time()
    for _ in range(1000):
        _ = torch.linalg.norm(x, ord=ord_val, dim=dim, keepdim=keepdim)
    end_time = time.time()

    return end_time - start_time


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_linalg_norm_perf_default(mode):
    """
    Feature: standard forward performance for linalg.norm.
    Description: test linalg.norm op performance with default parameters.
    Expectation: expect performance OK.
    """
    del mode

    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x_np = np.random.randn(100, 100, 100).astype(np.float32)

    ms_x = ms.Tensor(x_np)
    ms_perf = linalg_norm_forward_perf(ms_x, None, None, False)

    torch_x = torch.tensor(x_np)
    expect_perf = generate_expect_linalg_norm_forward_perf(torch_x, None, None, False)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_linalg_norm_perf_vector_norm(mode):
    """
    Feature: vector norm performance for linalg.norm.
    Description: test linalg.norm op performance with vector norm along dim.
    Expectation: expect performance OK.
    """
    del mode

    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x_np = np.random.randn(50, 100, 200).astype(np.float32)

    ms_x = ms.Tensor(x_np)
    ms_perf = linalg_norm_forward_perf(ms_x, 2, 1, False)

    torch_x = torch.tensor(x_np)
    expect_perf = generate_expect_linalg_norm_forward_perf(torch_x, 2, 1, False)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_linalg_norm_perf_matrix_norm(mode):
    """
    Feature: matrix norm performance for linalg.norm.
    Description: test linalg.norm op performance with matrix norm.
    Expectation: expect performance OK.
    """
    del mode

    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x_np = np.random.randn(10, 20, 100, 100).astype(np.float32)

    ms_x = ms.Tensor(x_np)
    ms_perf = linalg_norm_forward_perf(ms_x, 'fro', (2, 3), False)

    torch_x = torch.tensor(x_np)
    expect_perf = generate_expect_linalg_norm_forward_perf(torch_x, 'fro', (2, 3), False)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_linalg_norm_perf_large_tensor(mode):
    """
    Feature: large tensor performance for linalg.norm.
    Description: test linalg.norm op performance with large tensor.
    Expectation: expect performance OK.
    """
    del mode

    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x_np = np.random.randn(500, 1000).astype(np.float32)

    ms_x = ms.Tensor(x_np)
    ms_perf = linalg_norm_forward_perf(ms_x, None, None, False)

    torch_x = torch.tensor(x_np)
    expect_perf = generate_expect_linalg_norm_forward_perf(torch_x, None, None, False)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
