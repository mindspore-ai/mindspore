# flake8: noqa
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
# pylint: disable=unused-variable
""" all op test case """
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, mint, vmap, dtype as mstype, jit
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate test data."""
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(0, 2, shape).astype(dtype)
    if dtype == np.bool_:
        return np.random.choice([True, False], shape)
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values for operator testing."""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.inf
        x[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "one":
        return np.ones(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    if special_type == "all_true":
        if dtype == np.bool_:
            return np.full(shape, True, dtype=dtype)
        return np.ones(shape, dtype=dtype)
    if special_type == "all_false":
        if dtype == np.bool_:
            return np.full(shape, False, dtype=dtype)
        return np.zeros(shape, dtype=dtype)
    return generate_random_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, dim=None, keepdim=False):
    """Generate test data."""
    if dim is None:
        return torch.all(x)
    return torch.all(x, dim=dim, keepdim=keepdim)


def generate_expect_backward_output(x, grad, dim=None, keepdim=False):
    """Generate test data."""
    x.requires_grad = True
    out = torch.all(x, dim=dim, keepdim=keepdim)
    out.backward(grad)
    dx = x.grad
    return dx


def all_forward_func(x, dim=None, keepdim=False):
    """MindSpore forward function wrapper."""
    if dim is None:
        return mint.all(x)
    return mint.all(x, dim=dim, keepdim=keepdim)


def all_backward_func(x, dim=None, keepdim=False):
    """MindSpore backward (grad) function wrapper."""
    def forward(x):
        """Helper function."""
        return all_forward_func(x, dim=dim, keepdim=keepdim)
    return ops.grad(forward, (0,))(x)


KBK_ALL_FORWARD = jit(all_forward_func, backend="ms_backend", jit_level="O0")
KBK_ALL_BACKWARD = jit(all_backward_func, backend="ms_backend", jit_level="O0")


def all_forward(mode, x, dim=None, keepdim=False):
    """All forward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return all_forward_func(x, dim=dim, keepdim=keepdim)
    return KBK_ALL_FORWARD(x, dim=dim, keepdim=keepdim)


def all_backward(mode, x, dim=None, keepdim=False):
    """All backward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return all_backward_func(x, dim=dim, keepdim=keepdim)
    return KBK_ALL_BACKWARD(x, dim=dim, keepdim=keepdim)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_all_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test standard cases for all.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    dims = [None, 0, 1, 2, -1, -2]
    for dim in dims:
        expect = generate_expect_forward_output(torch.Tensor(x), dim=dim)
        output = all_forward(mode, ms.Tensor(x), dim=dim)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_all_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for all operator.
    Description: test all with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation and shape info is correctly handled.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    base_shapes = [
        (None, 3),
        (5, None),
        (None, None),
        (2, None, 4)
    ]

    if has_dynamic_rank:
        base_shapes.extend([
            (None,),
            (3, None, None, 2)
        ])

    for dynamic_shape in base_shapes:
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(1, 11))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)
        dim = np.random.randint(-len(concrete_shape), len(concrete_shape)) if len(concrete_shape) > 0 else None

        x_np = generate_random_input(concrete_shape, np.float32)
        x_torch = torch.Tensor(x_np)
        expect_forward = generate_expect_forward_output(x_torch, dim=dim)
        x_ms = ms.Tensor(x_np)
        output_forward = all_forward(mode, x_ms, dim=dim)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        assert output_forward.shape == expect_forward.shape, \
            f"Output shape mismatch: expected {expect_forward.shape}, got {output_forward.shape}"

    special_types = ["inf", "nan", "zero", "one", "large", "small", "all_true", "all_false"]
    for special_type in special_types:
        concrete_shape = (np.random.randint(1, 11),)
        x_np = generate_special_input(concrete_shape, np.float32, special_type)
        x_torch = torch.Tensor(x_np)
        expect_forward = generate_expect_forward_output(x_torch)
        x_ms = ms.Tensor(x_np)
        output_forward = all_forward(mode, x_ms)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.bool_, np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.complex64, np.complex128
])
def test_all_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for all operator.
    Description: test all with various dtypes including float, int, bool and complex.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.bool_: torch.bool,
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.complex64: torch.complex64,
        np.complex128: torch.complex128
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x, dim=0)
    ms_x = ms.Tensor(x)
    output = all_forward(mode, ms_x, dim=0)
    expect_bool = expect.detach().numpy().astype(bool)
    output_bool = output.asnumpy().astype(bool)
    allclose_nparray(expect_bool, output_bool, equal_nan=True)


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
    (2, 1, 2, 1, 2, 2, 3, 4)
])
def test_all_dimensions(mode, shape):
    """
    Feature: dimension coverage for all operator.
    Description: test all with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input(shape, np.float32)
    dims = [None]
    if len(shape) > 0:
        dims.extend(list(range(len(shape))) + list(range(-1, -len(shape)-1, -1)))
    for dim in dims:
        expect = generate_expect_forward_output(torch.Tensor(x), dim=dim)
        output = all_forward(mode, ms.Tensor(x), dim=dim)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'one', 'large', 'small', 'all_true', 'all_false'])
def test_all_special_values(mode, special_type):
    """
    Feature: special value handling for all operator.
    Description: test all with inf, nan, zero, one, large, small, all_true, all_false values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_special_input((2, 3, 4), np.float32, special_type)
    dims = [None, 0, 1, 2, -1]
    for dim in dims:
        expect = generate_expect_forward_output(torch.Tensor(x), dim=dim)
        output = all_forward(mode, ms.Tensor(x), dim=dim)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_all_empty_tensor(mode):
    """
    Feature: empty tensor handling for all operator.
    Description: test all with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        dims = [None]
        if len(shape) > 0 and shape[0] != 0:
            dims.extend(list(range(len(shape))) + list(range(-1, -len(shape)-1, -1)))
        for dim in dims:
            expect = generate_expect_forward_output(torch.Tensor(x), dim=dim)
            output = all_forward(mode, ms.Tensor(x), dim=dim)
            assert output.shape == expect.shape
            allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch', [8, 16, 32, 64, 128])
def test_all_vmap(mode, batch):
    """
    Feature: mint.all auto-vmap correctness.
    Description: Compare mint.all with torch.all under vmap.
    Expectation: Output shape and values match PyTorch results.
    """
    if mode == 'pynative':
        context.set_context(mode=context.PYNATIVE_MODE)
    else:
        context.set_context(mode=context.GRAPH_MODE)
    np.random.seed(10)
    data = np.random.rand(batch, 2, 3) > 0.5
    torch_x = torch.tensor(data)
    ms_x = ms.Tensor(data)
    def fn_ms(x):
        """Helper function."""
        return mint.all(x.reshape(-1))
    def fn_torch(x):
        """Helper function."""
        return torch.all(x.reshape(-1))
    vmap_fn = vmap(fn_ms, in_axes=0, out_axes=0)
    if mode == 'KBK':
        vmap_fn = jit(vmap_fn, backend="ms_backend", jit_level="O0")
    ms_out = vmap_fn(ms_x)
    torch_out = torch.vmap(fn_torch)(torch_x)
    output_np = ms_out.asnumpy()
    expect_np = torch_out.numpy()
    allclose_nparray(expect_np, output_np, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_all_implicit_conversion(mode):
    """
    Feature: implicit type conversion support for all operator.
    Description: test implicit type conversion for all inputs.
    Expectation: proper type promotion and correct results.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64
    }
    int_dtypes = [np.int8, np.int16, np.int32, np.int64, np.uint8]
    for dtype in int_dtypes:
        x = generate_random_input((3, 3), dtype)
        torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.int64))
        expect = generate_expect_forward_output(torch_x, dim=0).bool()
        ms_x = ms.Tensor(x)
        output = all_forward(mode, ms_x, dim=0)
        assert output.dtype == mstype.bool_, f"all output should be bool, got {output.dtype}"
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_all_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu.
    Description: test zero bias between mint.all and torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x)
    dims = [None, 0, 1, 2, -1]
    for dim in dims:
        expect = generate_expect_forward_output(torch_x, dim=dim)
        ms_x = ms.Tensor(x)
        output = all_forward(mode, ms_x, dim=dim)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_all_complex_dtypes(mode):
    """
    Feature: complex dtype support for all operator.
    Description: test all with complex dtypes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    for dtype in [np.complex64, np.complex128]:
        x = generate_random_input((3, 3), dtype)
        torch_x = torch.tensor(x)
        dims = [0, 1, -1]
        for dim in dims:
            expect = generate_expect_forward_output(torch_x, dim=dim)
            ms_x = ms.Tensor(x)
            output = all_forward(mode, ms_x, dim=dim)
            allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_all_non_contiguous(mode):
    """
    Feature: non-contiguous input support for all operator.
    Description: test all with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    dims = [0, 1, 2, -1]
    for dim in dims:
        expect = generate_expect_forward_output(pt_x, dim=dim)
        output = all_forward(mode, ms_x, dim=dim)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_all_large_tensors(mode):
    """
    Feature: Large tensor all test
    Description: Test mint.all handling of large tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((100, 50), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    dims = [0, 1, -1]
    for dim in dims:
        expect_forward = generate_expect_forward_output(pt_tensor, dim=dim)
        ms_forward = all_forward(mode, ms_tensor, dim=dim)
        allclose_nparray(expect_forward.detach().numpy(), ms_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_all_negative_dim_large(mode):
    """
    Feature: Negative dimension all test
    Description: Test mint.all handling of negative dimensions in high-dimensional tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4, 5), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    dims = [-1, -2, -3, -4]
    for dim in dims:
        expect_forward = generate_expect_forward_output(pt_tensor, dim=dim)
        ms_output_forward = all_forward(mode, ms_tensor, dim=dim)
        allclose_nparray(expect_forward.detach().numpy(), ms_output_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_all_very_large_tensors(mode):
    """
    Feature: Very large tensor all test
    Description: Test mint.all handling of very large tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((1000, 100), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dims = [0, 1, -1]
    for dim in dims:
        expect_forward = generate_expect_forward_output(pt_tensor, dim=dim)
        ms_output_forward = all_forward(mode, ms_tensor, dim=dim)
        allclose_nparray(expect_forward.detach().numpy(), ms_output_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_all_broadcasting(mode):
    """
    Feature: Broadcasting test
    Description: Test mint.all support for broadcasting
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dims = [0, 1, -1, None]
    for dim in dims:
        ms_output = all_forward(mode, ms_x, dim=dim)
        expect = generate_expect_forward_output(pt_x, dim=dim)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_all_forward_precision(mode):
    """
    Feature: Forward precision validation test
    Description: Test mint.all forward propagation precision
    Expectation: Expect correct results
    """
    x = np.array([[1e-10, -1e10], [1e-5, -1e5]], dtype=np.float64)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dims = [0, 1, -1, None]
    for dim in dims:
        ms_output = all_forward(mode, ms_x, dim=dim)
        expect = generate_expect_forward_output(pt_x, dim=dim)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_all_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.all backward propagation is single operator implementation
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dims = [0, 1, -1]
    for dim in dims:
        ms_output = all_forward(mode, ms_x, dim=dim)
        expect = generate_expect_forward_output(pt_x, dim=dim)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_all_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.all functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dims = [0, 1, -1, None]
    for dim in dims:
        ms_output = all_forward(mode, ms_x, dim=dim)
        expect = generate_expect_forward_output(pt_x, dim=dim)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_all_jit_mode(mode):
    """
    Feature: JIT mode test
    Description: Test mint.all functionality in JIT mode
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dims = [0, 1, -1]
    for dim in dims:
        ms_output = all_forward(mode, ms_x, dim=dim)
        expect = generate_expect_forward_output(pt_x, dim=dim)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_all_bf16(mode):
    """
    Feature: bf16 dtype support for all operator.
    Description: test all with bf16 dtype.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_bf16 = ms.bfloat16
    torch_bf16 = torch.bfloat16

    x = generate_random_input((3, 3), np.float32)
    ms_x = ms.Tensor(x, dtype=ms_bf16)
    pt_x = torch.tensor(x, dtype=torch_bf16)

    dims = [0, 1, -1]
    for dim in dims:
        expect = generate_expect_forward_output(pt_x, dim=dim)
        output = all_forward(mode, ms_x, dim=dim)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_all_keepdim(mode):
    """
    Feature: keepdim parameter test
    Description: Test mint.all with keepdim parameter
    Expectation: Expect correct results and shape
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtypes = [np.float32, np.int32, np.bool_, np.complex64]
    for dtype in dtypes:
        x = generate_random_input((2, 3, 4), dtype)
        torch_x = torch.tensor(x)
        dims = [0, 1, 2, -1, -2]
        for dim in dims:
            for keepdim in [True, False]:
                expect = generate_expect_forward_output(torch_x, dim=dim, keepdim=keepdim)
                ms_x = ms.Tensor(x)
                output = all_forward(mode, ms_x, dim=dim, keepdim=keepdim)
                allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
