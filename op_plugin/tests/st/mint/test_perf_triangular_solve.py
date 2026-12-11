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
"""mint.triangular_solve performance test cases."""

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


np.random.seed(42)
torch.manual_seed(42)


def generate_triangular_matrix(batch, n, dtype=np.float32, upper=True):
    """Generate invertible triangular matrix."""
    shape = (n, n) if batch is None else (batch, n, n)
    matrix = np.random.uniform(-1, 1, shape).astype(dtype)
    matrix = np.triu(matrix) if upper else np.tril(matrix)
    diag = np.arange(n)
    matrix[..., diag, diag] = np.random.uniform(1, 2, shape[:-1]).astype(dtype)
    return matrix


def generate_rhs(batch, n, k, dtype=np.float32):
    """Generate rhs tensor."""
    shape = (n, k) if batch is None else (batch, n, k)
    return np.random.uniform(-1, 1, shape).astype(dtype)


def triangular_solve_forward_perf(ms_rhs, ms_matrix, loops=200):
    """Measure MindSpore triangular_solve forward performance."""
    for _ in range(loops):
        _ = mint.triangular_solve(ms_rhs, ms_matrix)
    _pynative_executor.sync()

    start = time.time()
    for _ in range(loops):
        _ = mint.triangular_solve(ms_rhs, ms_matrix)
    _pynative_executor.sync()
    return time.time() - start


def torch_forward_perf(pt_rhs, pt_matrix, loops=200):
    """Measure PyTorch triangular_solve forward performance."""
    for _ in range(loops):
        _ = torch.triangular_solve(pt_rhs, pt_matrix)

    start = time.time()
    for _ in range(loops):
        _ = torch.triangular_solve(pt_rhs, pt_matrix)
    return time.time() - start


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative"])
@pytest.mark.parametrize("batch,n,k", [(None, 64, 32), (16, 32, 16), (32, 32, 8)])
def test_perf_triangular_solve_forward(mode, batch, n, k):
    """
    Feature: triangular_solve forward performance.
    Description: benchmark MindSpore and torch forward on representative 2D/3D inputs.
    Expectation: forward time after background noise deduction stays within 1.1x torch baseline.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")

    rhs_np = generate_rhs(batch, n, k)
    matrix_np = generate_triangular_matrix(batch, n)
    ms_rhs = ms.Tensor(rhs_np)
    ms_matrix = ms.Tensor(matrix_np)
    pt_rhs = torch.tensor(rhs_np)
    pt_matrix = torch.tensor(matrix_np)

    ms_out = mint.triangular_solve(ms_rhs, ms_matrix)
    pt_out = torch.triangular_solve(pt_rhs, pt_matrix)
    allclose_nparray(pt_out[0].detach().numpy(), ms_out[0].asnumpy(), rtol=0, atol=0)
    allclose_nparray(pt_out[1].detach().numpy(), ms_out[1].asnumpy(), rtol=0, atol=0)

    ms_perf = triangular_solve_forward_perf(ms_rhs, ms_matrix)
    pt_perf = torch_forward_perf(pt_rhs, pt_matrix)
    assert np.less(ms_perf - BACKGROUND_NOISE, pt_perf * 1.1).all(), (
        f"Forward perf regression: ms={ms_perf}, torch={pt_perf}"
    )
