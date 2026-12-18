# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
# either express or implied. See the License for the specific
# language governing permissions and limitations under the
# License.
# ============================================================================
""" zero_ op test case """
# pylint: disable=import-error
import pytest
import numpy as np
import mindspore as ms
from mindspore import jit, mint, nn
import torch
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate random input data."""
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_expect_forward_output(x):
    """Generate expected forward output using PyTorch."""
    x = x * 1
    x.zero_()
    return x


def zero__forward_func(x):
    """MindSpore forward function for zero_."""
    x = x * 1
    x.zero_()
    return x


def run_zero_forward(mode, ms_x):
    """Run zero_ forward under pynative or KBK mode."""
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        return zero__forward_func(ms_x)
    return jit(zero__forward_func, backend="ms_backend", jit_level="O0")(ms_x)


class ZeroInplaceNet(nn.Cell):  # pylint: disable=too-few-public-methods
    """Cell wrapper for dynamic shape/rank zero_ tests."""

    def construct(self, x):
        """Apply zero_ inplace op."""
        return zero__forward_func(x)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zero__std(mode):
    """
    Feature: standard forward features for zero_.
    Description: test function zero_ with tensor inputs.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = zero__forward_func(ms_x)
    else:
        output = jit(zero__forward_func, backend="ms_backend", jit_level="O0")(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert np.all(output.asnumpy() == 0)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),
    (1,),
    (2, 3),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 2, 2, 3, 4),
    (2, 2, 2, 2, 2, 2),
    (2, 1, 1, 1, 1, 1, 1),
    (2, 1, 1, 1, 1, 1, 1, 1),
])
def test_zero__dimensions(mode, shape):
    """
    Feature: dimension coverage for zero_ operator.
    Description: test zero_ with 0D to 5D inputs.
    Expectation: results match PyTorch implementation.
    """
    dtype = np.float32
    x = generate_random_input(shape, dtype)
    expect = generate_expect_forward_output(torch.Tensor(x))

    ms_x = ms.Tensor(x, dtype=ms.float32)
    output = run_zero_forward(mode, ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert np.all(output.asnumpy() == 0)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.bool_,
])
def test_zero__dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for zero_ operator.
    Description: test zero_ with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.bool_: torch.bool,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x)

    ms_x = ms.Tensor(x)
    output = run_zero_forward(mode, ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert np.all(output.asnumpy() == 0)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zero__empty_tensor(mode):
    """
    Feature: empty tensor handling for zero_ operator.
    Description: test zero_ with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.Tensor(x))

        ms_x = ms.Tensor(x)
        output = run_zero_forward(mode, ms_x)

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zero__non_contiguous(mode):
    """
    Feature: non-contiguous input support for zero_ operator.
    Description: test zero_ with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    expect = generate_expect_forward_output(pt_x)

    ms_x_base = ms.Tensor(x)
    ms_x_non_contig = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x_non_contig.is_contiguous()

    output = run_zero_forward(mode, ms_x_non_contig)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert np.all(output.asnumpy() == 0)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zero__inf_nan_and_value_ranges(mode):
    """
    Feature: inf/nan and value range coverage for zero_.
    Description: test zero_ with inf, -inf, nan and extreme values.
    Expectation: results match PyTorch and become all zeros.
    """
    x = np.array([np.inf, -np.inf, np.nan, 1e20, -1e20, 1e-20, -1e-20], dtype=np.float32)
    expect = generate_expect_forward_output(torch.tensor(x))
    output = run_zero_forward(mode, ms.Tensor(x))
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert np.all(output.asnumpy() == 0)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zero__bfloat16(mode):
    """
    Feature: bfloat16 coverage for zero_.
    Description: test zero_ with bfloat16 input.
    Expectation: results match PyTorch after float32 cast for comparison.
    """
    x = generate_random_input((3, 4), np.float32)
    expect = generate_expect_forward_output(torch.tensor(x, dtype=torch.bfloat16))
    output = run_zero_forward(mode, ms.Tensor(x, dtype=ms.bfloat16))
    allclose_nparray(expect.float().detach().numpy(), output.float().asnumpy(), equal_nan=True)
    assert np.all(output.float().asnumpy() == 0)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_zero__dynamic_shape_rank(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank coverage for zero_.
    Description: test zero_ with dynamic shape and optional dynamic rank.
    Expectation: outputs match PyTorch and keep expected runtime shape.
    """
    if mode == 'pynative':
        test_shapes = [(2, 3), (5, 3)] if not has_dynamic_rank else [(2, 3), (2, 3, 4)]
        for shape in test_shapes:
            x = generate_random_input(shape, np.float32)
            expect = generate_expect_forward_output(torch.tensor(x))
            output = run_zero_forward(mode, ms.Tensor(x))
            assert output.shape == shape
            allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
        return

    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    net = ZeroInplaceNet()
    if has_dynamic_rank:
        x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    else:
        x_dyn = ms.Tensor(shape=[None, 3], dtype=ms.float32)
    net.set_inputs(x_dyn)
    net = jit(net, backend="ms_backend", jit_level="O0")
    test_shapes = [(2, 3), (5, 3)] if not has_dynamic_rank else [(2, 3), (2, 3, 4)]
    for shape in test_shapes:
        x = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.tensor(x))
        output = net(ms.Tensor(x))
        assert output.shape == shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
