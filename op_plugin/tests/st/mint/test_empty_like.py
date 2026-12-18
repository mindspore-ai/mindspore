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
""" empty_like op test case """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import compare_shape_dtype
import torch


np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_expect_forward_output(x):
    """Generate test data."""
    return torch.empty_like(x)


def empty_like_forward_func(x):
    """MindSpore forward function wrapper."""
    return mint.empty_like(x)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_empty_like_std(mode):
    """
    Feature: standard forward features.
    Description: test function empty_like.
    Expectation: expect correct shape and dtype.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = empty_like_forward_func(ms.Tensor(x))
    else:
        output = (jit(empty_like_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    # Compare by framework tool (align with other ops' usage)
    compare_shape_dtype(expect.detach().numpy(), output.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_empty_like_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for empty_like operator.
    Description: test empty_like with various dtypes.
    Expectation: output shape and dtype match input.
    """
    x = generate_random_input((2, 3, 4), dtype)
    torch_dtype_map = {np.float16: torch.float16,
                       np.float32: torch.float32,
                       np.float64: torch.float64}
    torch_x = torch.tensor(x,
                           dtype=torch_dtype_map.get(dtype,
                                                     torch.float32))
    expect = generate_expect_forward_output(torch_x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = empty_like_forward_func(ms.Tensor(x))
    else:
        output = (jit(empty_like_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    compare_shape_dtype(expect.detach().numpy(), output.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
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
def test_empty_like_dimensions(mode, shape):
    """
    Feature: dimension coverage for empty_like operator.
    Description: test empty_like with 0D to 8D inputs.
    Expectation: output shape matches input.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x)

    if mode == 'pynative':
        output = empty_like_forward_func(ms.Tensor(x))
    else:
        output = (jit(empty_like_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    compare_shape_dtype(expect.detach().numpy(), output.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_empty_like_empty_tensor(mode):
    """
    Feature: empty tensor support for empty_like operator.
    Description: test empty_like with empty tensors.
    Expectation: output shape matches input.
    """
    shapes = [(0,), (2, 0), (0, 3, 4)]

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    for shape in shapes:
        x = np.random.uniform(-1, 1, shape).astype(np.float32)
        torch_x = torch.tensor(x, dtype=torch.float32)
        expect = generate_expect_forward_output(torch_x)

        if mode == 'pynative':
            output = empty_like_forward_func(ms.Tensor(x))
        else:
            output = (jit(empty_like_forward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms.Tensor(x))

        assert output.shape == expect.shape
        compare_shape_dtype(expect.detach().numpy(), output.asnumpy())
