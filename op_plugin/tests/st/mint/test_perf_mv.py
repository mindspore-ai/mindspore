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
"""Performance test for mv operator"""
import time
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE


WARMUP = 200
LOOPS = 500


def generate_random_input(shape, dtype):
    """Generate random input data for testing."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def mv_forward_perf(input_tensor, vec_tensor):
    """Get MindSpore mv forward performance."""
    for _ in range(WARMUP):
        _ = mint.mv(input_tensor, vec_tensor)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(LOOPS):
        _ = mint.mv(input_tensor, vec_tensor)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def torch_forward_perf(input_tensor, vec_tensor):
    """Get PyTorch mv forward performance."""
    for _ in range(WARMUP):
        _ = torch.mv(input_tensor, vec_tensor)

    start = time.time()
    for _ in range(LOOPS):
        _ = torch.mv(input_tensor, vec_tensor)
    end = time.time()
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('shape', [
    (10, 100),
    (100, 1000),
    (1000, 5000),
])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mv_perf(mode, shape, dtype):
    """
    Feature: mv forward performance.
    Description: Compare MindSpore and torch forward performance.
    Expectation: MindSpore <= 1.1x torch after removing background noise.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    input_np = generate_random_input(shape, dtype)
    vec_np = generate_random_input((shape[1],), dtype)

    ms_input = ms.Tensor(input_np)
    ms_vec = ms.Tensor(vec_np)

    torch_dtype = torch.float32 if dtype == np.float32 else torch.float64
    pt_input = torch.tensor(input_np, dtype=torch_dtype)
    pt_vec = torch.tensor(vec_np, dtype=torch_dtype)

    ms_perf = mv_forward_perf(ms_input, ms_vec)
    torch_perf = torch_forward_perf(pt_input, pt_vec)

    assert np.less(ms_perf - BACKGROUND_NOISE, torch_perf * 1.1).all()
