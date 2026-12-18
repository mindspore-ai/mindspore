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
"""transpose_ext op performance test case."""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import numpy as np
import mindspore as ms
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import pytest


def _get_transpose_ext():
    """Get transpose_ext from auto_generate if available."""
    return getattr(ms.ops.auto_generate, "transpose_ext", None)


def transpose_forward_perf(ms_x, dim0, dim1, warmup=100, iters=1000):
    """MindSpore transpose_ext forward performance."""
    transpose_ext = _get_transpose_ext()
    if transpose_ext is None:
        pytest.skip("transpose_ext not in auto_generate; rebuild with transpose_ext_op.yaml")
    for _ in range(warmup):
        _ = transpose_ext(ms_x, dim0, dim1)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(iters):
        _ = transpose_ext(ms_x, dim0, dim1)
    _pynative_executor.sync()
    return (time.time() - start) / iters


def torch_transpose_forward_perf(pt_x, dim0, dim1, warmup=100, iters=1000):
    """PyTorch transpose forward performance."""
    for _ in range(warmup):
        _ = torch.transpose(pt_x, dim0, dim1)
    start = time.time()
    for _ in range(iters):
        _ = torch.transpose(pt_x, dim0, dim1)
    return (time.time() - start) / iters


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('shape', [(128, 256), (64, 128, 64)])
def test_transpose_forward_perf(mode, shape):
    """
    Feature: transpose_ext forward performance.
    Description: MindSpore transpose_ext E2E time <= 1.1x PyTorch (after subtracting BACKGROUND_NOISE).
    Expectation: performance within 110% of PyTorch.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    np.random.seed(0)
    x_np = np.random.randn(*shape).astype(np.float32)
    dim0, dim1 = 0, 1
    ms_x = ms.Tensor(x_np)
    pt_x = torch.tensor(x_np)
    ms_time = transpose_forward_perf(ms_x, dim0, dim1)
    torch_time = torch_transpose_forward_perf(pt_x, dim0, dim1)
    assert ms_time - BACKGROUND_NOISE <= torch_time * 1.1, (
        f"transpose_ext perf: ms={ms_time}, torch={torch_time}, noise={BACKGROUND_NOISE}"
    )
