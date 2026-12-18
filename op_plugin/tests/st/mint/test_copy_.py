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
""" copy_ op test case """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, jit, mint
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch


# Set fixed random seed for reproducibility
np.random.seed(42)


def generate_random_input(shape, dtype, low=-1.0, high=1.0):
    """Generate random input data"""
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(low, high, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(low, high, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(low, high, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate special input data"""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.inf
        if x.size > 1:
            x[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(dst, src):
    """Generate test data."""
    dst = dst * 1
    dst.copy_(src)
    return dst


def generate_expect_backward_output(dst, src, grad):
    """Generate test data."""
    src.requires_grad = True
    dst = dst * 1
    out = dst.copy_(src)
    out.backward(grad)
    d_src = src.grad
    return d_src


def copy__forward_func(dst, src):
    """MindSpore forward function wrapper."""
    dst = dst * 1
    dst.copy_(src)
    return dst


def copy__backward_func(dst, src):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(copy__forward_func, (1,))(dst, src)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_copy__std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function copy_.
    Expectation: expect correct result.
    """
    dst = generate_random_input((2, 3, 4), np.float32)
    src = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(dst),
                                            torch.Tensor(src))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(dst), torch.Tensor(src), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = copy__forward_func(ms.Tensor(dst), ms.Tensor(src))
        output_grad = copy__backward_func(ms.Tensor(dst), ms.Tensor(src))
    else:
        output = (jit(copy__forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(dst), ms.Tensor(src))
        output_grad = (jit(copy__backward_func, backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(dst),
                                            ms.Tensor(src))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.complex64, np.complex128, np.bool_
])
def test_copy__dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for copy_ operator.
    Description: test copy_ with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dst = generate_random_input((3, 3), dtype)
    src = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.complex64: torch.complex64,
        np.complex128: torch.complex128,
        np.bool_: torch.bool
    }
    torch_dst = torch.tensor(dst,
                             dtype=torch_dtype_map.get(dtype,
                                                       torch.float32))
    torch_src = torch.tensor(src,
                             dtype=torch_dtype_map.get(dtype,
                                                       torch.float32))
    expect = generate_expect_forward_output(torch_dst, torch_src)
    ms_dst = ms.Tensor(dst)
    ms_src = ms.Tensor(src)
    if mode == 'pynative':
        output = copy__forward_func(ms_dst, ms_src)
    else:
        output = (jit(copy__forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_dst, ms_src)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    # Test backward only for float types
    if np.issubdtype(dtype, np.floating) and dtype != np.float16:
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_dst, torch_src, torch.Tensor(grad))
        if mode == 'pynative':
            output_grad = copy__backward_func(ms_dst, ms_src)
        else:
            output_grad = (jit(copy__backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_dst, ms_src)
        allclose_nparray(expect_grad.detach().numpy(),
                         output_grad.asnumpy(), equal_nan=True)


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
    (2, 1, 2, 1, 2, 2, 3, 4)  # 8D
])
def test_copy__dimensions(mode, shape):
    """
    Feature: dimension coverage for copy_ operator.
    Description: test copy_ with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    dst = generate_random_input(shape, dtype)
    src = generate_random_input(shape, dtype)
    torch_dst = torch.tensor(dst, dtype=torch.float32)
    torch_src = torch.tensor(src, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_dst, torch_src)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_dst, torch_src, torch.Tensor(grad))
    ms_dst = ms.Tensor(dst, dtype=ms.float32)
    ms_src = ms.Tensor(src, dtype=ms.float32)
    if mode == 'pynative':
        output = copy__forward_func(ms_dst, ms_src)
        output_grad = copy__backward_func(ms_dst, ms_src)
    else:
        output = (jit(copy__forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_dst, ms_src)
        output_grad = (jit(copy__backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_dst, ms_src)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type',
                         ['inf', 'nan', 'zero', 'large', 'small'])
def test_copy__special_values(mode, special_type):
    """
    Feature: special value handling for copy_ operator.
    Description: test copy_ with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dst = generate_random_input((2, 3, 4), np.float32)
    src = generate_special_input((2, 3, 4), np.float32, special_type)
    expect = generate_expect_forward_output(torch.Tensor(dst),
                                            torch.Tensor(src))
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(dst), torch.Tensor(src), torch.Tensor(grad))
    ms_dst = ms.Tensor(dst)
    ms_src = ms.Tensor(src)
    if mode == 'pynative':
        output = copy__forward_func(ms_dst, ms_src)
        output_grad = copy__backward_func(ms_dst, ms_src)
    else:
        output = (jit(copy__forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_dst, ms_src)
        output_grad = (jit(copy__backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_dst, ms_src)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_copy__empty_tensor(mode):
    """
    Feature: empty tensor handling for copy_ operator.
    Description: test copy_ with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        dst = generate_random_input(shape, np.float32)
        src = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.Tensor(dst),
                                                torch.Tensor(src))
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch.Tensor(dst), torch.Tensor(src), torch.Tensor(grad))
        ms_dst = ms.Tensor(dst)
        ms_src = ms.Tensor(src)
        if mode == 'pynative':
            output = copy__forward_func(ms_dst, ms_src)
            output_grad = copy__backward_func(ms_dst, ms_src)
        else:
            output = (jit(copy__forward_func, backend="ms_backend",
                          jit_level="O0"))(ms_dst, ms_src)
            output_grad = (jit(copy__backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_dst, ms_src)
        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_grad.detach().numpy(),
                         output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_copy__non_contiguous(mode):
    """
    Feature: non-contiguous input support for copy_ operator.
    Description: test copy_ with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    dst = generate_random_input((2, 3, 4), dtype)
    src = generate_random_input((2, 3, 4), dtype)
    pt_dst_base = torch.tensor(dst, dtype=torch.float32)
    pt_dst = pt_dst_base.transpose(0, 1)
    pt_src_base = torch.tensor(src, dtype=torch.float32)
    pt_src = pt_src_base.transpose(0, 1)
    assert not pt_dst.is_contiguous()
    assert not pt_src.is_contiguous()

    expect = generate_expect_forward_output(pt_dst, pt_src)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        pt_dst, pt_src, torch.Tensor(grad))

    ms_dst_base = ms.Tensor(dst)
    ms_dst = mint.transpose(ms_dst_base, 0, 1)
    ms_src_base = ms.Tensor(src)
    ms_src = mint.transpose(ms_src_base, 0, 1)
    assert not ms_dst.is_contiguous()
    assert not ms_src.is_contiguous()
    if mode == 'pynative':
        output = copy__forward_func(ms_dst, ms_src)
        output_grad = copy__backward_func(ms_dst, ms_src)
    else:
        output = (jit(copy__forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_dst, ms_src)
        output_grad = (jit(copy__backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_dst, ms_src)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape_pair', [
    ((2, 3), (2, 3)),  # Same shape
    ((2, 3), (3,)),  # Broadcast last dim
    ((2, 1, 3), (3,)),  # Broadcast multiple dims
    ((2, 3, 4), (4,)),  # 3D with 1D
])
def test_copy__broadcast(mode, shape_pair):
    """
    Feature: broadcasting for copy_ operator.
    Description: test copy_ with different shape combinations.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape_dst, shape_src = shape_pair
    dst = generate_random_input(shape_dst, np.float32)
    src = generate_random_input(shape_src, np.float32)
    expect = generate_expect_forward_output(torch.Tensor(dst),
                                            torch.Tensor(src))
    ms_dst = ms.Tensor(dst)
    ms_src = ms.Tensor(src)
    if mode == 'pynative':
        output = copy__forward_func(ms_dst, ms_src)
    else:
        output = (jit(copy__forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_dst, ms_src)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
