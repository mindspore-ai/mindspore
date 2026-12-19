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
"""diag op performance test case"""
# pylint: disable=import-error,W0613
import time
import mindspore as ms
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import numpy as np
import pytest


def generate_random_input(shape, dtype):
    """Generate random input data."""
    return np.random.randn(*shape).astype(dtype)


def diag_vector_forward_perf(input_data):
    """Get MindSpore diag forward performance for 1-D input."""
    input_tensor = ms.Tensor(input_data)
    for _ in range(1000):
        _ = input_tensor.diag(0)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = input_tensor.diag(0)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def generate_expect_diag_vector_forward_perf(input_data):
    """Get PyTorch diag forward performance for 1-D input."""
    input_tensor = torch.Tensor(input_data)
    for _ in range(1000):
        _ = input_tensor.diag(0)

    start = time.time()
    for _ in range(1000):
        _ = input_tensor.diag(0)
    end = time.time()
    return end - start


def diag_matrix_forward_perf(input_data):
    """Get MindSpore diag forward performance for 2-D input."""
    input_tensor = ms.Tensor(input_data)
    for _ in range(1000):
        _ = input_tensor.diag(0)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = input_tensor.diag(0)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def generate_expect_diag_matrix_forward_perf(input_data):
    """Get PyTorch diag forward performance for 2-D input."""
    input_tensor = torch.Tensor(input_data)
    for _ in range(1000):
        _ = input_tensor.diag(0)

    start = time.time()
    for _ in range(1000):
        _ = input_tensor.diag(0)
    end = time.time()
    return end - start


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_perf_diag_vector(mode):  # pylint: disable=unused-argument
    """
    Feature: standard forward performance for diag with 1-D input.
    Description: test diag performance on vector input.
    Expectation: MindSpore performance is within 110% of PyTorch.
    """
    shape = (1024,)
    input_data = generate_random_input(shape, np.float32)
    ms_perf = diag_vector_forward_perf(input_data)
    expect_perf = generate_expect_diag_vector_forward_perf(input_data)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_perf_diag_matrix(mode):  # pylint: disable=unused-argument
    """
    Feature: standard forward performance for diag with 2-D input.
    Description: test diag performance on matrix input.
    Expectation: MindSpore performance is within 110% of PyTorch.
    """
    shape = (1024, 1024)
    input_data = generate_random_input(shape, np.float32)
    ms_perf = diag_matrix_forward_perf(input_data)
    expect_perf = generate_expect_diag_matrix_forward_perf(input_data)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
