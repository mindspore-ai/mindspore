# Copyright 2024 Huawei Technologies Co., Ltd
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
""" zeros_like op test case """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_expect_forward_output(x):
    """Generate test data."""
    return torch.zeros_like(x)


def zeros_like_forward_func(x):
    """MindSpore forward function wrapper."""
    return mint.zeros_like(x)


def zeros_like_backward_func(x):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(zeros_like_forward_func, (0,))(x)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_zeros_like_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function zeros_like.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))
    expect_grad = generate_expect_forward_output(torch.Tensor(x))

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = zeros_like_forward_func(ms.Tensor(x))
        output_grad = zeros_like_backward_func(ms.Tensor(x))
    else:
        output = (jit(zeros_like_forward_func, backend="ms_backend", jit_level="O0"))(
            ms.Tensor(x)
        )
        output_grad = (
            jit(zeros_like_backward_func, backend="ms_backend", jit_level="O0")
        )(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)
