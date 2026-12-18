#!/usr/bin/env python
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
"""mint.nn.KLDivLoss performance test cases"""
# pylint: disable=import-error
import time
import numpy as np
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
import torch
import torch.nn.functional as F
import pytest
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark

np.random.seed(42)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_nn_kl_div_loss_perf(mode):
    """
    Feature: Performance test for mint.nn.KLDivLoss.
    Description: Compare mint.nn.KLDivLoss forward against torch F.kl_div.
    Expectation: (ms_time - noise) <= torch_time * 1.1.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    batch, classes = 256, 1000
    logits_np = np.random.randn(batch, classes).astype(np.float32)
    target_np = np.random.rand(batch, classes).astype(np.float32)
    target_np = target_np / target_np.sum(axis=1, keepdims=True)

    ms_input = ms.Tensor(logits_np)
    ms_input_log = mint.nn.functional.log_softmax(ms_input, dim=-1)
    ms_target = ms.Tensor(target_np)
    criterion = mint.nn.KLDivLoss(reduction="mean", log_target=False)

    for _ in range(500):
        _ = criterion(ms_input_log, ms_target)
    _pynative_executor.sync()

    start = time.time()
    for _ in range(500):
        _ = criterion(ms_input_log, ms_target)
    _pynative_executor.sync()
    ms_perf = time.time() - start

    torch_input = torch.tensor(logits_np)
    torch_input_log = F.log_softmax(torch_input, dim=-1)
    torch_target = torch.tensor(target_np)

    for _ in range(500):
        _ = F.kl_div(torch_input_log, torch_target, reduction="mean", log_target=False)

    start = time.time()
    for _ in range(500):
        _ = F.kl_div(torch_input_log, torch_target, reduction="mean", log_target=False)
    torch_perf = time.time() - start

    assert ms_perf - BACKGROUND_NOISE < torch_perf * 1.1, (
        f"Performance regression: ms={ms_perf:.4f}s, torch={torch_perf:.4f}s"
    )
