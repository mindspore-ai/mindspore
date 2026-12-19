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

"""elu op performance test case"""
import time
import numpy as np
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
import torch
import pytest
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_elu_perf(mode):
    """
    Feature: ELU performance test
    Description: Test mint.nn.ELU performance vs torch.nn.ELU
    Expectation: Performance should be within acceptable range
    """
    _ = mode  # mode is used by test framework
    shape = (10, 10, 10, 10, 10, 10)  # 1M elements
    x_np = np.random.randn(*shape).astype(np.float32)
    alpha = 1.0

    # MindSpore perf
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms_x = ms.Tensor(x_np)
    for _ in range(1000):  # warmup
        _ = mint.nn.functional.elu(ms_x, alpha=alpha)
    _pynative_executor.sync()

    start = time.time()
    for _ in range(1000):
        _ = mint.nn.functional.elu(ms_x, alpha=alpha)
    _pynative_executor.sync()
    ms_perf = time.time() - start

    # PyTorch perf
    torch_x = torch.tensor(x_np)
    for _ in range(1000):  # warmup
        _ = torch.nn.functional.elu(torch_x, alpha=alpha)

    start = time.time()
    for _ in range(1000):
        _ = torch.nn.functional.elu(torch_x, alpha=alpha)
    torch_perf = time.time() - start

    assert ms_perf - BACKGROUND_NOISE < torch_perf * 1.1
