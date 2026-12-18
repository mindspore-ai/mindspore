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
"""allclose op test case (mint.allclose vs torch.allclose)"""
# pylint: disable=unused-variable

import pytest
import numpy as np
import torch

import mindspore as ms
from mindspore import context, mint, vmap
from mindspore.nn import Cell

from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def _set_mode(mode):
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def _ms_allclose(x, y, rtol=1e-05, atol=1e-08, equal_nan=False):
    """Normalize MindSpore allclose output to python bool."""
    out = mint.allclose(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan)
    if isinstance(out, ms.Tensor):
        return bool(out.asnumpy())
    return bool(out)


def _torch_allclose(x, y, rtol=1e-05, atol=1e-08, equal_nan=False):
    return bool(torch.allclose(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan))


def _gen_input(shape, np_dtype, is_other=False):
    """Generate random input data for allclose/isclose family ops."""
    if np_dtype == np.bool_:
        return np.random.choice([True, False], shape)
    if np.issubdtype(np_dtype, np.integer):
        return np.random.randint(-5, 6, shape).astype(np_dtype)
    # floating
    base = np.random.uniform(-10, 10, shape).astype(np_dtype)
    if is_other:
        base = base + np.random.uniform(-1e-6, 1e-6, shape).astype(np_dtype)
    return base


class AllCloseNet(Cell):  # pylint: disable=too-few-public-methods
    """Network wrapper for mint.allclose (for dynamic-shape tests)."""

    def __init__(self, rtol=1e-05, atol=1e-08, equal_nan=False):
        super().__init__()
        self.rtol = rtol
        self.atol = atol
        self.equal_nan = equal_nan

    def construct(self, x, y):
        """Compute allclose."""
        return mint.allclose(x, y, rtol=self.rtol, atol=self.atol, equal_nan=self.equal_nan)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_allclose_default_params(mode):
    """
    Feature: default parameter scenario.
    Description: Compare mint.allclose with torch.allclose under default params.
    Expectation: Same boolean result.
    """
    _set_mode(mode)
    x = _gen_input((2, 3, 4), np.float32)
    y = x + np.random.uniform(-1e-7, 1e-7, (2, 3, 4)).astype(np.float32)
    ms_out = _ms_allclose(ms.Tensor(x), ms.Tensor(y))
    torch_out = _torch_allclose(torch.tensor(x), torch.tensor(y))
    allclose_nparray(np.array([torch_out]), np.array([ms_out]))


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('rtol, atol, equal_nan', [
    (1e-05, 1e-08, False),
    (1e-03, 1e-06, False),
    (1, 0, False),
    (True, False, False),
    (1e-05, 1e-08, True),
])
def test_allclose_param_cast_and_equal_nan(mode, rtol, atol, equal_nan):
    """
    Feature: parameter coverage (rtol/atol type cast + equal_nan).
    Description: rtol/atol accept float/int/bool; equal_nan changes NaN handling.
    Expectation: Same boolean result as torch.allclose.
    """
    _set_mode(mode)
    x = _gen_input((3, 3), np.float32)
    y = x.copy()
    y[0, 0] = np.nan
    x[0, 0] = np.nan
    ms_out = _ms_allclose(ms.Tensor(x), ms.Tensor(y), rtol=rtol, atol=atol, equal_nan=equal_nan)
    torch_out = _torch_allclose(torch.tensor(x), torch.tensor(y), rtol=rtol, atol=atol, equal_nan=equal_nan)
    allclose_nparray(np.array([torch_out]), np.array([ms_out]))


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),
    (1,),
    (2, 3),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 2, 2, 3, 4),
    (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4),
    (2, 1, 2, 1, 2, 2, 3, 4),
])
def test_allclose_dimensions_0d_to_8d(mode, shape):
    """
    Feature: input dimension coverage (0D-8D).
    Description: Compare mint.allclose with torch.allclose across shapes.
    Expectation: Same boolean result.
    """
    _set_mode(mode)
    x = _gen_input(shape, np.float32)
    y = x + np.random.uniform(-1e-7, 1e-7, shape).astype(np.float32)
    ms_out = _ms_allclose(ms.Tensor(x), ms.Tensor(y))
    torch_out = _torch_allclose(torch.tensor(x), torch.tensor(y))
    allclose_nparray(np.array([torch_out]), np.array([ms_out]))


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape_pair', [
    ((2, 3), (3,)),
    ((2, 1, 3), (3,)),
    ((1,), (2, 3)),
    ((2, 3, 4), (1, 4)),
    ((2, 3, 4), (2, 1, 1)),
])
def test_allclose_broadcast(mode, shape_pair):
    """
    Feature: broadcasting support.
    Description: Compare mint.allclose with torch.allclose for broadcastable shapes.
    Expectation: Same boolean result.
    """
    _set_mode(mode)
    shape_a, shape_b = shape_pair
    x = _gen_input(shape_a, np.float32)
    y = _gen_input(shape_b, np.float32)
    ms_out = _ms_allclose(ms.Tensor(x), ms.Tensor(y))
    torch_out = _torch_allclose(torch.tensor(x), torch.tensor(y))
    allclose_nparray(np.array([torch_out]), np.array([ms_out]))


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [(0,), (2, 0), (0, 3, 4)])
def test_allclose_empty_tensor(mode, shape):
    """
    Feature: empty tensor support.
    Description: Compare mint.allclose with torch.allclose for empty tensors.
    Expectation: Same boolean result.
    """
    _set_mode(mode)
    x = np.empty(shape, dtype=np.float32)
    y = np.empty(shape, dtype=np.float32)
    ms_out = _ms_allclose(ms.Tensor(x), ms.Tensor(y))
    torch_out = _torch_allclose(torch.tensor(x), torch.tensor(y))
    allclose_nparray(np.array([torch_out]), np.array([ms_out]))


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('equal_nan', [False, True])
def test_allclose_inf_nan(mode, equal_nan):
    """
    Feature: inf/nan handling.
    Description: Validate NaN/Inf behavior controlled by equal_nan.
    Expectation: Same boolean result as torch.allclose.
    """
    _set_mode(mode)
    x = np.array([np.inf, -np.inf, np.nan, 1.0], dtype=np.float32)
    y = np.array([np.inf, -np.inf, np.nan, 1.0], dtype=np.float32)
    ms_out = _ms_allclose(ms.Tensor(x), ms.Tensor(y), equal_nan=equal_nan)
    torch_out = _torch_allclose(torch.tensor(x), torch.tensor(y), equal_nan=equal_nan)
    allclose_nparray(np.array([torch_out]), np.array([ms_out]))


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_allclose_non_contiguous(mode):
    """
    Feature: non-contiguous input support.
    Description: Compare mint.allclose with torch.allclose using transposed (non-contiguous) views.
    Expectation: Same boolean result.
    """
    _set_mode(mode)
    x = _gen_input((2, 3, 4), np.float32)
    y = x.copy()
    torch_x = torch.tensor(x).transpose(1, 2)
    torch_y = torch.tensor(y).transpose(1, 2)
    ms_x = ms.Tensor(x).transpose(1, 2)
    ms_y = ms.Tensor(y).transpose(1, 2)
    ms_out = _ms_allclose(ms_x, ms_y)
    torch_out = _torch_allclose(torch_x, torch_y)
    allclose_nparray(np.array([torch_out]), np.array([ms_out]))


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_allclose_value_range(mode):
    """
    Feature: input value range.
    Description: Test extreme values (very large/small) for numeric stability.
    Expectation: Same boolean result as torch.allclose.
    """
    _set_mode(mode)
    x = np.array([1e-30, -1e-20, 1e20, -1e30], dtype=np.float64)
    y = x + np.array([1e-35, -1e-25, 1e15, -1e25], dtype=np.float64)
    ms_out = _ms_allclose(ms.Tensor(x), ms.Tensor(y), rtol=1e-05, atol=1e-08)
    torch_out = _torch_allclose(torch.tensor(x), torch.tensor(y), rtol=1e-05, atol=1e-08)
    allclose_nparray(np.array([torch_out]), np.array([ms_out]))


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_allclose_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage.
    Description: Validate supported float dtypes match torch.allclose behavior.
    Expectation: Same boolean result.
    """
    _set_mode(mode)
    shape = (3, 3)
    x_np = _gen_input(shape, dtype)
    y_np = _gen_input(shape, dtype, is_other=True)

    torch_dtype = getattr(torch, dtype.__name__)
    x_torch = torch.tensor(x_np, dtype=torch_dtype)
    y_torch = torch.tensor(y_np, dtype=torch_dtype)
    x_ms = ms.Tensor(x_np)
    y_ms = ms.Tensor(y_np)

    torch_out = _torch_allclose(x_torch, y_torch)
    ms_out = _ms_allclose(x_ms, y_ms)
    allclose_nparray(np.array([torch_out]), np.array([ms_out]))


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_allclose_dynamic_shape(mode):
    """
    Feature: dynamic shape support (Graph mode).
    Description: Use set_inputs with dynamic first dimension to verify compilation and execution.
    Expectation: Results match torch.allclose for each concrete shape.
    """
    _set_mode(mode)

    net = AllCloseNet()
    x_dyn = ms.Tensor(shape=[None, 3], dtype=ms.float32)
    y_dyn = ms.Tensor(shape=[None, 3], dtype=ms.float32)
    net.set_inputs(x_dyn, y_dyn)

    for n in [2, 5]:
        x = _gen_input((n, 3), np.float32)
        y = x + np.random.uniform(-1e-7, 1e-7, (n, 3)).astype(np.float32)
        ms_out = net(ms.Tensor(x), ms.Tensor(y))
        torch_out = _torch_allclose(torch.tensor(x), torch.tensor(y))
        if isinstance(ms_out, ms.Tensor):
            ms_result = bool(ms_out.asnumpy())
        else:
            ms_result = bool(ms_out)
        allclose_nparray(np.array([torch_out]), np.array([ms_result]))


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_allclose_vmap(mode, batch_size):
    """
    Feature: vmap support.
    Description: vmap over batch dimension; output should be batch of bool scalars.
    Expectation: Match per-sample torch.allclose results.
    """
    _set_mode(mode)

    # If mint.allclose returns python bool, vmap is not applicable.
    probe = mint.allclose(ms.Tensor([1.0], dtype=ms.float32), ms.Tensor([1.0], dtype=ms.float32))
    if not isinstance(probe, ms.Tensor):
        pytest.skip("mint.allclose returns Python bool; vmap scenario not involved.")

    x = _gen_input((batch_size, 3, 4), np.float32)
    y = x + np.random.uniform(-1e-7, 1e-7, (batch_size, 3, 4)).astype(np.float32)
    ms_x = ms.Tensor(x)
    ms_y = ms.Tensor(y)

    def f(a, b):
        return mint.allclose(a, b)

    out = vmap(f, in_axes=(0, 0))(ms_x, ms_y)

    expect = []
    tx = torch.tensor(x)
    ty = torch.tensor(y)
    for i in range(batch_size):
        expect.append(torch.allclose(tx[i], ty[i]))
    expect = np.array(expect, dtype=np.bool_)

    allclose_nparray(expect, out.asnumpy().astype(np.bool_), equal_nan=True)
