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
"""mint.remainder functional tests."""

import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import jit, mint, ops, vmap

from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def _set_mode(mode):
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def _generate_data(shape, dtype, offset=0):
    """Generate deterministic non-zero remainder inputs for the requested dtype."""
    size = 1 if shape == () else int(np.prod(shape))
    base = np.arange(offset + 1, offset + size + 1, dtype=np.float64)
    if shape != ():
        base = base.reshape(shape)
    if np.issubdtype(dtype, np.integer):
        x = ((base.astype(np.int64) * 3) % 17) - 8
        y = ((base.astype(np.int64) * 5) % 7) + 1
        return x.astype(dtype), y.astype(dtype)
    if np.issubdtype(dtype, np.floating):
        x = ((base * 1.75) % 19.0) - 9.5
        y = ((base * 1.25) % 7.0) + 0.5
        sign = np.where((base.astype(np.int64) % 2) == 0, -1.0, 1.0)
        y = y * sign
        return x.astype(dtype), y.astype(dtype)
    x_real = ((base * 1.5) % 13.0) - 6.0
    x_imag = ((base * 2.5) % 9.0) - 4.0
    y_real = ((base * 1.2) % 7.0) + 1.0
    y_imag = ((base * 0.8) % 5.0) - 2.0
    y_imag = np.where(np.abs(y_imag) < 0.2, y_imag + 0.5, y_imag)
    return (x_real + 1j * x_imag).astype(dtype), (y_real + 1j * y_imag).astype(dtype)


def remainder_forward_func(input_x, other):
    return mint.remainder(input_x, other)


def remainder_forward_kw_func(input_x, other):
    return mint.remainder(input=input_x, other=other)


def remainder_backward_input_func(input_x, other):
    return ops.grad(remainder_forward_func, (0,))(input_x, other)


def remainder_backward_both_func(input_x, other):
    return ops.grad(remainder_forward_func, (0, 1))(input_x, other)


def remainder_vmap_forward_func(input_x, other):
    return vmap(remainder_forward_func, in_axes=(0, 0), out_axes=0)(input_x, other)


def remainder_vmap_backward_func(input_x, other):
    return ops.grad(lambda x, y: remainder_vmap_forward_func(x, y).sum(), (0, 1))(input_x, other)


def remainder_forward(mode, input_x, other, kw=False):
    func = remainder_forward_kw_func if kw else remainder_forward_func
    if mode == "pynative":
        return func(input_x, other)
    return jit(func, backend="ms_backend", jit_level="O0")(input_x, other)


def remainder_backward_input(mode, input_x, other):
    if mode == "pynative":
        return remainder_backward_input_func(input_x, other)
    return jit(remainder_backward_input_func, backend="ms_backend", jit_level="O0")(input_x, other)


def remainder_backward_both(mode, input_x, other):
    if mode == "pynative":
        return remainder_backward_both_func(input_x, other)
    return jit(remainder_backward_both_func, backend="ms_backend", jit_level="O0")(input_x, other)


def remainder_vmap_forward(mode, input_x, other):
    if mode == "pynative":
        return remainder_vmap_forward_func(input_x, other)
    return jit(remainder_vmap_forward_func, backend="ms_backend", jit_level="O0")(input_x, other)


def remainder_vmap_backward(mode, input_x, other):
    if mode == "pynative":
        return remainder_vmap_backward_func(input_x, other)
    return jit(remainder_vmap_backward_func, backend="ms_backend", jit_level="O0")(input_x, other)


def _compare_remainder_backward(mode, x, y):
    """Compare backward gradients between MindSpore and PyTorch."""
    ms_x = ms.Tensor(x)
    ms_y = ms.Tensor(y)
    ms_dx, ms_dy = remainder_backward_both(mode, ms_x, ms_y)

    pt_x = torch.tensor(x, requires_grad=True)
    pt_y = torch.tensor(y, requires_grad=True)
    pt_out = torch.remainder(pt_x, pt_y)
    pt_out.backward(torch.ones_like(pt_out))

    allclose_nparray(pt_x.grad.detach().numpy(), ms_dx.asnumpy(), 0, 0, equal_nan=True)
    allclose_nparray(pt_y.grad.detach().numpy(), ms_dy.asnumpy(), 0, 0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_remainder_interface(mode):
    """
    Feature: mint.remainder.
    Description: Verify positional and keyword invocation.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    x = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], dtype=np.float32)
    y = np.array([-1.5, -2.0, -3.5, 1.5, 2.0, 3.5], dtype=np.float32)
    ms_x = ms.Tensor(x)
    ms_y = ms.Tensor(y)

    ms_out = remainder_forward(mode, ms_x, ms_y)
    ms_out_kw = remainder_forward(mode, ms_x, ms_y, kw=True)
    pt_out = torch.remainder(torch.tensor(x), torch.tensor(y))

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), 0, 0, equal_nan=True)
    allclose_nparray(pt_out.detach().numpy(), ms_out_kw.asnumpy(), 0, 0, equal_nan=True)
    _compare_remainder_backward(mode, x, y)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_remainder_tensor_tensor_forward_backward(mode, dtype):
    """
    Feature: mint.remainder.
    Description: Verify tensor-tensor forward and backward for float dtypes.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    x, y = _generate_data((2, 3), dtype)
    ms_x = ms.Tensor(x)
    ms_y = ms.Tensor(y)
    ms_out = remainder_forward(mode, ms_x, ms_y)
    ms_dx, ms_dy = remainder_backward_both(mode, ms_x, ms_y)

    pt_x = torch.tensor(x, requires_grad=True)
    pt_y = torch.tensor(y, requires_grad=True)
    pt_out = torch.remainder(pt_x, pt_y)
    pt_out.backward(torch.ones_like(pt_out))

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), 0, 0, equal_nan=True)
    allclose_nparray(pt_x.grad.detach().numpy(), ms_dx.asnumpy(), 0, 0, equal_nan=True)
    allclose_nparray(pt_y.grad.detach().numpy(), ms_dy.asnumpy(), 0, 0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype, scalar", [(np.float32, 2.5), (np.float64, -3.5)])
def test_remainder_tensor_scalar_forward_backward(mode, dtype, scalar):
    """
    Feature: mint.remainder.
    Description: Verify tensor-scalar forward and backward.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    x, _ = _generate_data((2, 3), dtype, offset=11)
    ms_x = ms.Tensor(x)
    ms_out = remainder_forward(mode, ms_x, scalar)
    ms_dx = remainder_backward_input(mode, ms_x, scalar)

    pt_x = torch.tensor(x, requires_grad=True)
    pt_out = torch.remainder(pt_x, scalar)
    pt_out.backward(torch.ones_like(pt_out))

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), 0, 0, equal_nan=True)
    allclose_nparray(pt_x.grad.detach().numpy(), ms_dx.asnumpy(), 0, 0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
def test_remainder_integer_dtypes(mode, dtype):
    """
    Feature: mint.remainder.
    Description: Verify forward results for integer dtypes.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    x, y = _generate_data((3, 4), dtype, offset=23)
    ms_out = remainder_forward(mode, ms.Tensor(x), ms.Tensor(y))
    pt_out = torch.remainder(torch.tensor(x), torch.tensor(y))
    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), 0, 0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_remainder_broadcast(mode):
    """
    Feature: mint.remainder.
    Description: Verify broadcast behavior.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    x, _ = _generate_data((2, 3, 4), np.float32, offset=41)
    _, y = _generate_data((1, 3, 1), np.float32, offset=59)
    ms_x = ms.Tensor(x)
    ms_y = ms.Tensor(y)
    ms_out = remainder_forward(mode, ms_x, ms_y)
    ms_dx, ms_dy = remainder_backward_both(mode, ms_x, ms_y)

    pt_x = torch.tensor(x, requires_grad=True)
    pt_y = torch.tensor(y, requires_grad=True)
    pt_out = torch.remainder(pt_x, pt_y)
    pt_out.backward(torch.ones_like(pt_out))

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), 0, 0, equal_nan=True)
    allclose_nparray(pt_x.grad.detach().numpy(), ms_dx.asnumpy(), 0, 0, equal_nan=True)
    allclose_nparray(pt_y.grad.detach().numpy(), ms_dy.asnumpy(), 0, 0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(), (2,), (2, 3), (1, 2, 3), (1, 1, 2, 3), (1, 1, 1, 2, 3), (1, 1, 1, 1, 2, 3),
                                   (1, 1, 1, 1, 1, 2, 3)])
def test_remainder_dimension_coverage(mode, shape):
    """
    Feature: mint.remainder.
    Description: Verify 0D to 8D input coverage.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    x, y = _generate_data(shape, np.float32, offset=77)
    ms_out = remainder_forward(mode, ms.Tensor(x), ms.Tensor(y))
    pt_out = torch.remainder(torch.tensor(x), torch.tensor(y))
    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), 0, 0, equal_nan=True)
    _compare_remainder_backward(mode, x, y)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_remainder_dimension_coverage_8d(mode):
    """
    Feature: mint.remainder.
    Description: Verify 8D input coverage.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    shape = (1, 1, 1, 1, 1, 1, 2, 3)
    x, y = _generate_data(shape, np.float32, offset=89)
    ms_out = remainder_forward(mode, ms.Tensor(x), ms.Tensor(y))
    pt_out = torch.remainder(torch.tensor(x), torch.tensor(y))
    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), 0, 0, equal_nan=True)
    _compare_remainder_backward(mode, x, y)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype_x, dtype_y", [(np.int32, np.float32), (np.float16, np.float64)])
def test_remainder_dtype_promotion(mode, dtype_x, dtype_y):
    """
    Feature: mint.remainder.
    Description: Verify type promotion across mixed input dtypes.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    x, _ = _generate_data((2, 3), dtype_x, offset=101)
    _, y = _generate_data((2, 3), dtype_y, offset=119)
    ms_out = remainder_forward(mode, ms.Tensor(x), ms.Tensor(y))
    pt_out = torch.remainder(torch.tensor(x), torch.tensor(y))
    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), 0, 0, equal_nan=True)
    if np.issubdtype(dtype_x, np.floating) and np.issubdtype(dtype_y, np.floating):
        _compare_remainder_backward(mode, x, y)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("has_dynamic_rank", [False, True])
def test_remainder_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: mint.remainder.
    Description: Verify dynamic shape and rank support for remainder.
    Expectation: Results match PyTorch and output shapes are correct.
    """
    _set_mode(mode)
    base_shapes = [(None, 3), (5, None), (None, None), (2, None, 4)]
    if has_dynamic_rank:
        base_shapes.extend([(None,), (3, None, None, 2)])

    for dynamic_shape in base_shapes:
        concrete_shape = []
        for dim in dynamic_shape:
            concrete_shape.append(np.random.randint(1, 11) if dim is None else dim)
        concrete_shape = tuple(concrete_shape)
        x, y = _generate_data(concrete_shape, np.float32, offset=131)
        ms_x = ms.Tensor(x)
        ms_y = ms.Tensor(y)
        ms_out = remainder_forward(mode, ms_x, ms_y)
        ms_dx, ms_dy = remainder_backward_both(mode, ms_x, ms_y)

        pt_x = torch.tensor(x, requires_grad=True)
        pt_y = torch.tensor(y, requires_grad=True)
        pt_out = torch.remainder(pt_x, pt_y)
        pt_out.backward(torch.ones_like(pt_out))

        allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), 0, 0, equal_nan=True)
        allclose_nparray(pt_x.grad.detach().numpy(), ms_dx.asnumpy(), 0, 0, equal_nan=True)
        allclose_nparray(pt_y.grad.detach().numpy(), ms_dy.asnumpy(), 0, 0, equal_nan=True)
        assert ms_out.shape == concrete_shape
        assert ms_dx.shape == concrete_shape
        assert ms_dy.shape == concrete_shape


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_remainder_inf_nan(mode):
    """
    Feature: mint.remainder.
    Description: Verify inf and nan propagation.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    x = np.array([np.inf, -np.inf, np.nan, -4.0], dtype=np.float32)
    y = np.array([2.0, -3.0, 4.0, np.nan], dtype=np.float32)
    ms_out = remainder_forward(mode, ms.Tensor(x), ms.Tensor(y))
    pt_out = torch.remainder(torch.tensor(x), torch.tensor(y))
    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), 0, 0, equal_nan=True)
    _compare_remainder_backward(mode, x, y)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(0,), (2, 0), (2, 0, 3)])
def test_remainder_empty_tensor(mode, shape):
    """
    Feature: mint.remainder.
    Description: Verify empty tensor support.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    x = np.empty(shape, dtype=np.float32)
    y = np.full(shape, 2.5, dtype=np.float32)
    ms_out = remainder_forward(mode, ms.Tensor(x), ms.Tensor(y))
    pt_out = torch.remainder(torch.tensor(x), torch.tensor(y))
    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), 0, 0, equal_nan=True)
    _compare_remainder_backward(mode, x, y)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_remainder_non_contiguous(mode):
    """
    Feature: mint.remainder.
    Description: Verify non-contiguous input support.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    x, y = _generate_data((2, 3, 4), np.float32, offset=137)

    pt_x_base = torch.tensor(x, requires_grad=True)
    pt_y_base = torch.tensor(y, requires_grad=True)
    pt_x = pt_x_base.transpose(0, 1)
    pt_y = pt_y_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    assert not pt_y.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_y_base = ms.Tensor(y)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    ms_y = mint.transpose(ms_y_base, 0, 1)
    assert not ms_x.is_contiguous()
    assert not ms_y.is_contiguous()

    ms_out = remainder_forward(mode, ms_x, ms_y)
    ms_dx, ms_dy = remainder_backward_both(mode, ms_x, ms_y)

    pt_out = torch.remainder(pt_x, pt_y)
    pt_out.backward(torch.ones_like(pt_out))

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), 0, 0, equal_nan=True)
    allclose_nparray(pt_x_base.grad.detach().numpy().transpose(1, 0, 2), ms_dx.asnumpy(), 0, 0, equal_nan=True)
    allclose_nparray(pt_y_base.grad.detach().numpy().transpose(1, 0, 2), ms_dy.asnumpy(), 0, 0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_remainder_vmap(mode, batch_size):
    """
    Feature: mint.remainder.
    Description: Verify vmap support.
    Expectation: Results match PyTorch.
    """
    _set_mode(mode)
    x, y = _generate_data((batch_size, 2, 3), np.float32, offset=173)
    ms_x = ms.Tensor(x)
    ms_y = ms.Tensor(y)
    ms_out = remainder_vmap_forward(mode, ms_x, ms_y)
    ms_dx, ms_dy = remainder_vmap_backward(mode, ms_x, ms_y)

    pt_x = torch.tensor(x, requires_grad=True)
    pt_y = torch.tensor(y, requires_grad=True)
    pt_out = torch.stack([torch.remainder(pt_x[i], pt_y[i]) for i in range(batch_size)], dim=0)
    pt_out.sum().backward()

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), 0, 0, equal_nan=True)
    allclose_nparray(pt_x.grad.detach().numpy(), ms_dx.asnumpy(), 0, 0, equal_nan=True)
    allclose_nparray(pt_y.grad.detach().numpy(), ms_dy.asnumpy(), 0, 0, equal_nan=True)
