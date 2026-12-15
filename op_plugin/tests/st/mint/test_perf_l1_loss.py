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
""" l1_loss performance test case """
import time
import pytest
import numpy as np
import torch
import torch.nn.functional as F
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark


def ms_perf(input_tensor, target_tensor, reduction):
    """Measure MindSpore forward performance."""
    for _ in range(1000):
        mint.nn.functional.l1_loss(input_tensor, target_tensor, reduction=reduction)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        mint.nn.functional.l1_loss(input_tensor, target_tensor, reduction=reduction)
    _pynative_executor.sync()
    return time.time() - start


def torch_perf(input_tensor, target_tensor, reduction):
    """Measure PyTorch forward performance."""
    for _ in range(1000):
        F.l1_loss(input_tensor, target_tensor, reduction=reduction)
    start = time.time()
    for _ in range(1000):
        F.l1_loss(input_tensor, target_tensor, reduction=reduction)
    return time.time() - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('shape', [(1024, 1024), (128, 256, 64)])
def test_perf_l1_loss_forward(mode, shape):
    """
    Feature: L1Loss forward performance.
    Description: Test l1_loss forward performance on CPU with large shapes.
    Expectation: MindSpore performance is within 1.1x of PyTorch.
    """
    _ = mode  # Handle unused argument pylint W0613
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    input_data = np.random.randn(*shape).astype(np.float32)
    ms_time = ms_perf(ms.Tensor(input_data), ms.Tensor(input_data), 'mean')
    pt_time = torch_perf(torch.tensor(input_data), torch.tensor(input_data), 'mean')
    print(f"MS Time: {ms_time:.4f}s, PT Time: {pt_time:.4f}s")
    assert np.less(ms_time - BACKGROUND_NOISE, pt_time * 1.1).all()
