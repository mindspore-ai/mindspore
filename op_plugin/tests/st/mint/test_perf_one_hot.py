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
"""mint.nn.functional.one_hot performance test cases"""
import time

import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def one_hot_forward_func(indices, num_classes):
    """MindSpore one_hot forward function."""
    return mint.nn.functional.one_hot(indices, num_classes)


KBK_ONE_HOT_FORWARD = jit(one_hot_forward_func, backend="ms_backend", jit_level="O0")


def one_hot_forward(mode, indices, num_classes):
    """One_hot forward wrapper for pynative and KBK."""
    if mode == "pynative":
        return one_hot_forward_func(indices, num_classes)
    return KBK_ONE_HOT_FORWARD(indices, num_classes)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape,num_classes",
    [
        ((100,), 10),
        ((1000,), 100),
        ((10000,), 1000),
        ((100, 100), 100),
        ((1000, 100), 1000),
        ((100, 1000), 100),
    ],
)
def test_perf_nn_functional_one_hot(mode, shape, num_classes):
    """
    Feature: Performance test for mint.nn.functional.one_hot.
    Description: Test one-hot encoding performance with various input sizes.
    Expectation: Forward results match PyTorch and meet performance criteria;
    backward performance is not applicable because one_hot uses integer indices
    and is non-differentiable.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    indices_np = np.random.randint(0, num_classes, size=shape).astype(np.int64)

    # PyTorch timing
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    for _ in range(5):
        _ = torch.nn.functional.one_hot(pt_indices, num_classes)
    start_pt = time.time()
    for _ in range(10):
        pt_out = torch.nn.functional.one_hot(pt_indices, num_classes)
    pt_time = (time.time() - start_pt) / 10

    # MindSpore timing
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    for _ in range(5):
        _ = one_hot_forward(mode, ms_indices, num_classes)
    start_ms = time.time()
    for _ in range(10):
        ms_out = one_hot_forward(mode, ms_indices, num_classes)
    ms_time = (time.time() - start_ms) / 10

    # Verify correctness
    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    assert np.less(ms_time - BACKGROUND_NOISE, pt_time * 1.1).all(), (
        f"One_hot perf regression: ms={ms_time}, torch={pt_time}"
    )

    print(
        f"Shape: {shape}, num_classes: {num_classes}, "
        f"PyTorch: {pt_time:.4f}s, MindSpore: {ms_time:.4f}s"
    )
