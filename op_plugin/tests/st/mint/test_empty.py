# Copyright 2025 Huawei Technologies Co., Ltd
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
""" empty op test case """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import compare_shape_dtype
import torch

np.random.seed(42)


def generate_expect_forward_output(size, dtype):
    """Return torch reference tensor for empty with given size and dtype."""
    return torch.empty(size, dtype=dtype)


def empty_forward_func(size, dtype):
    """Call MindSpore mint.empty with given size and dtype."""
    return mint.empty(size, dtype=dtype)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_empty_std(mode):
    """
    Feature: standard forward features.
    Description: test function empty.
    Expectation: expect correct result (uninitialized content).
    Only check shape and dtype.
    """
    size = (2, 3, 4)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = empty_forward_func(size, ms.float16)
    else:
        output = (jit(empty_forward_func, backend="ms_backend",
                      jit_level="O0"))(size, ms.float16)
    expect = generate_expect_forward_output(size, torch.float16)
    compare_shape_dtype(expect.detach().numpy(), output.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    (ms.float16, torch.float16),
    (ms.float32, torch.float32),
    (ms.float64, torch.float64),
])
def test_empty_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for empty operator.
    Description: test empty with various dtypes.
    Expectation: output shape and dtype match PyTorch.
    """
    ms_dtype, torch_dtype = dtype
    size = (2, 3, 4)
    expect = generate_expect_forward_output(size, torch_dtype)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = empty_forward_func(size, ms_dtype)
    else:
        output = (jit(empty_forward_func, backend="ms_backend",
                      jit_level="O0"))(size, ms_dtype)

    compare_shape_dtype(expect.detach().numpy(), output.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('size', [
    (),  # 0D
    (1,),  # 1D
    (2, 3),  # 2D
    (2, 3, 4),  # 3D
    (2, 2, 3, 4),  # 4D
    (2, 2, 2, 3, 4),  # 5D
    (2, 1, 2, 2, 3, 4),  # 6D
    (1, 2, 1, 2, 2, 3, 4),  # 7D
    (2, 1, 2, 1, 2, 2, 3, 4),  # 8D
])
def test_empty_dimensions(mode, size):
    """
    Feature: dimension coverage for empty operator.
    Description: test empty with 0D to 8D outputs.
    Expectation: output shape and dtype match PyTorch.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    expect = generate_expect_forward_output(size, torch.float32)

    if mode == 'pynative':
        output = empty_forward_func(size, ms.float32)
    else:
        output = (jit(empty_forward_func, backend="ms_backend",
                      jit_level="O0"))(size, ms.float32)

    compare_shape_dtype(expect.detach().numpy(), output.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_empty_empty_size(mode):
    """
    Feature: empty tensor support for empty operator.
    Description: test empty with empty sizes.
    Expectation: output shape matches PyTorch.
    """
    sizes = [(0,), (2, 0), (0, 3, 4)]

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    for size in sizes:
        expect = torch.empty(size, dtype=torch.float32)

        if mode == 'pynative':
            output = empty_forward_func(size, ms.float32)
        else:
            output = (jit(empty_forward_func, backend="ms_backend",
                          jit_level="O0"))(size, ms.float32)

        assert output.shape == expect.shape
        compare_shape_dtype(expect.detach().numpy(), output.asnumpy())
