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
"""Performance test cases for searchsorted op."""

import time
import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import context, mint
from mindspore.common.api import _pynative_executor

from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE


def generate_searchsorted_inputs(shape, dtype):
    """Generate sorted_sequence and values for performance tests."""
    sorted_sequence = np.sort(np.random.uniform(-100.0, 100.0, shape).astype(dtype), axis=-1)
    values = np.random.uniform(-100.0, 100.0, shape).astype(dtype)
    return sorted_sequence, values


def run_ms_forward_perf(ms_sorted, ms_values, loops):
    """Run MindSpore forward performance with sync."""
    for _ in range(20):
        _ = mint.searchsorted(ms_sorted, ms_values, out_int32=False, right=False)
    _pynative_executor.sync()

    start = time.time()
    for _ in range(loops):
        _ = mint.searchsorted(ms_sorted, ms_values, out_int32=False, right=False)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def run_torch_forward_perf(torch_sorted, torch_values, loops):
    """Run PyTorch forward performance."""
    for _ in range(20):
        _ = torch.searchsorted(torch_sorted, torch_values, out_int32=False, right=False)

    start = time.time()
    for _ in range(loops):
        _ = torch.searchsorted(torch_sorted, torch_values, out_int32=False, right=False)
    end = time.time()
    return end - start


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_searchsorted_perf_forward(mode):
    """
    Feature: searchsorted performance test.
    Description:
      - Forward end-to-end time (minus framework noise) should be <= 1.1x PyTorch CPU.
    Expectation: performance meets thresholds.
    """
    del mode
    context.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")

    input_shape = (256, 512)
    loops = 100

    sorted_sequence, values = generate_searchsorted_inputs(input_shape, np.float32)
    ms_sorted = ms.Tensor(sorted_sequence)
    ms_values = ms.Tensor(values)

    torch_sorted = torch.tensor(sorted_sequence, dtype=torch.float32)
    torch_values = torch.tensor(values, dtype=torch.float32)

    ms_forward = run_ms_forward_perf(ms_sorted, ms_values, loops)
    torch_forward = run_torch_forward_perf(torch_sorted, torch_values, loops)

    print(f"\nSearchsorted Forward Perf: MS {ms_forward:.6f}s, PT {torch_forward:.6f}s")

    assert ms_forward - BACKGROUND_NOISE <= torch_forward * 1.1, (
        f"Forward perf regression: MS {ms_forward:.6f}s (noise {BACKGROUND_NOISE}) "
        f"vs PT {torch_forward:.6f}s"
    )
