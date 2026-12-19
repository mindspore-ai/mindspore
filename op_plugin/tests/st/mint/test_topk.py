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

"""topk op test case"""
# pylint: disable=unused-variable
import torch
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


def generate_random_input(shape, dtype):
    """Generate test data."""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    if np.issubdtype(dtype, np.bool_):
        return np.random.choice([True, False], shape).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate gradient tensor filled with ones."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(
        x,
        k,
        dim=-1,
        largest=True,
        sorted_output=True):
    """Generate expected forward output using PyTorch."""
    return torch.topk(x, k, dim=dim, largest=largest, sorted=sorted_output)


def generate_expect_backward_output(x, k, dim, largest, sorted_output, grad):
    """Generate expected backward output using PyTorch."""
    x.requires_grad = True
    values, indices = torch.topk(
        x, k, dim=dim, largest=largest, sorted=sorted_output)
    values.backward(grad)
    dx = x.grad
    return dx


def generate_special_input(shape, dtype, special_type):
    """
    Generate input data with special values for operator testing.
    """
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x.flat[0] = np.inf
        if len(x.flatten()) > 1:
            x.flat[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x.flat[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        if np.issubdtype(dtype, np.integer):
            return np.full(shape, np.iinfo(dtype).max // 2, dtype=dtype)
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    if special_type == "negative":
        if np.issubdtype(dtype, np.integer):
            return np.random.randint(-100, -1, shape).astype(dtype)
        return np.random.uniform(-100, -1, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def topk_forward_func(
        input_tensor,
        k,
        dim=-1,
        largest=True,
        sorted_output=True):
    """MindSpore forward function wrapper."""
    return mint.topk(
        input_tensor,
        k,
        dim=dim,
        largest=largest,
        sorted=sorted_output)


def topk_backward_func(
        input_tensor,
        k,
        dim=-1,
        largest=True,
        sorted_output=True):
    """MindSpore backward (grad) function wrapper."""
    def forward_fn(x):
        values, indices = mint.topk(
            x, k, dim=dim, largest=largest, sorted=sorted_output)
        return values.sum()
    return ops.grad(forward_fn, (0,))(input_tensor)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_topk_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function topk.
    Expectation: expect correct result.
    """
    x = generate_random_input((3, 4, 5), np.float32)
    k = 3

    torch_x = torch.tensor(x)
    expect_values, expect_indices = generate_expect_forward_output(torch_x, k)

    grad = generate_ones_grad(expect_values.shape, expect_values.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, k, -1, True, True, torch.tensor(grad))

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_values, output_indices = topk_forward_func(ms_x, k)
        output_grad = topk_backward_func(ms_x, k)
    else:
        output_values, output_indices = (jit(topk_forward_func,
                                             backend="ms_backend",
                                             jit_level="O0"))(ms_x, k)
        output_grad = (jit(topk_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, k)

    allclose_nparray(
        expect_values.detach().numpy(),
        output_values.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_indices.detach().numpy(),
        output_indices.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float32, np.float64,
    np.int32, np.int64, np.uint8
])
def test_topk_different_dtypes(mode, dtype):
    """
    Feature: Topk test with different data types
    Description: Test mint.topk handling of different data types
    Expectation: Expect correct results
    """
    x = generate_random_input((3, 4, 5), dtype)
    k = 3

    torch_dtype_map = {
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect_values, expect_indices = generate_expect_forward_output(torch_x, k)

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_values, output_indices = topk_forward_func(ms_x, k)
    else:
        output_values, output_indices = (jit(topk_forward_func,
                                             backend="ms_backend",
                                             jit_level="O0"))(ms_x, k)

    allclose_nparray(
        expect_values.detach().numpy(),
        output_values.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_indices.detach().numpy(),
        output_indices.asnumpy(),
        equal_nan=True)

    # Test backward for types that support gradient computation
    if needs_backward(dtype):
        grad = generate_ones_grad(
            expect_values.shape,
            expect_values.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, k, -1, True, True, torch.tensor(grad))
        if mode == 'pynative':
            output_grad = topk_backward_func(ms_x, k)
        else:
            output_grad = (jit(topk_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x, k)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_topk_bf16(mode):
    """
    Feature: bfloat16 dtype for topk.
    Description: Test mint.topk with bf16 input; compare with torch after float32 cast.
    Expectation: forward and backward match torch_cpu.
    """
    np.random.seed(42)
    x_np = generate_random_input((2, 3, 4), np.float32)
    k = 3

    ms_x = ms.Tensor(x_np, dtype=ms.bfloat16)
    torch_x = torch.tensor(x_np, dtype=torch.bfloat16)

    expect_values, expect_indices = generate_expect_forward_output(torch_x, k)

    grad = generate_ones_grad(expect_values.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, k, -1, True, True, torch.tensor(grad, dtype=torch.bfloat16))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_values, output_indices = topk_forward_func(ms_x, k)
        output_grad = topk_backward_func(ms_x, k)
    else:
        output_values, output_indices = (jit(topk_forward_func,
                                             backend="ms_backend",
                                             jit_level="O0"))(ms_x, k)
        output_grad = (jit(topk_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, k)

    allclose_nparray(
        expect_values.detach().to(torch.float32).numpy(),
        output_values.float().asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_indices.detach().numpy(),
        output_indices.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad.detach().to(torch.float32).numpy(),
        output_grad.float().asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_topk_empty_tensor(mode):
    """
    Feature: Empty tensor support for topk.
    Description: Test mint.topk with an empty batch dimension.
    Expectation: forward and backward match torch_cpu.
    """
    x_np = generate_random_input((0, 5), np.float32)
    k = 5

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    ms_x = ms.Tensor(x_np, dtype=ms.float32)

    expect_values, expect_indices = generate_expect_forward_output(torch_x, k)
    grad = generate_ones_grad(expect_values.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, k, -1, True, True, torch.tensor(grad, dtype=torch.float32))

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output_values, output_indices = topk_forward_func(ms_x, k)
        output_grad = topk_backward_func(ms_x, k)
    else:
        output_values, output_indices = (jit(topk_forward_func,
                                             backend="ms_backend",
                                             jit_level="O0"))(ms_x, k)
        output_grad = (jit(topk_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, k)

    allclose_nparray(
        expect_values.detach().numpy(),
        output_values.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_indices.detach().numpy(),
        output_indices.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (5,),                    # 1D
    (3, 4),                  # 2D
    (2, 3, 4),               # 3D
    (2, 2, 3, 4),            # 4D
    (2, 2, 2, 3, 4),         # 5D
    (2, 1, 2, 2, 3, 4),      # 6D
    (1, 2, 1, 2, 2, 3, 4),   # 7D
    (2, 1, 2, 1, 2, 2, 3, 4)  # 8D
])
def test_topk_dimensions(mode, shape):
    """
    Feature: dimension coverage for topk operator.
    Description: test topk with 1D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input(shape, np.float32)
    k = min(3, shape[-1])  # k cannot exceed the size of the last dimension

    torch_x = torch.tensor(x)
    expect_values, expect_indices = generate_expect_forward_output(torch_x, k)

    grad = generate_ones_grad(expect_values.shape, expect_values.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, k, -1, True, True, torch.tensor(grad))

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output_values, output_indices = topk_forward_func(ms_x, k)
        output_grad = topk_backward_func(ms_x, k)
    else:
        output_values, output_indices = (jit(topk_forward_func,
                                             backend="ms_backend",
                                             jit_level="O0"))(ms_x, k)
        output_grad = (jit(topk_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, k)

    allclose_nparray(
        expect_values.detach().numpy(),
        output_values.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_indices.detach().numpy(),
        output_indices.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dim', [0, 1, 2, -1, -2])
def test_topk_different_dims(mode, dim):
    """
    Feature: Topk test with different dim parameters
    Description: Test mint.topk with various dimension specifications
    Expectation: Expect correct results for all dims
    """
    x = generate_random_input((3, 4, 5), np.float32)
    k = 2

    torch_x = torch.tensor(x)
    expect_values, expect_indices = generate_expect_forward_output(
        torch_x, k, dim=dim)

    grad = generate_ones_grad(expect_values.shape, expect_values.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, k, dim, True, True, torch.tensor(grad))

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_values, output_indices = topk_forward_func(ms_x, k, dim=dim)
        output_grad = topk_backward_func(ms_x, k, dim=dim)
    else:
        output_values, output_indices = (jit(topk_forward_func,
                                             backend="ms_backend",
                                             jit_level="O0"))(ms_x, k, dim, True, True)
        output_grad = (jit(topk_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, k, dim, True, True)

    allclose_nparray(
        expect_values.detach().numpy(),
        output_values.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_indices.detach().numpy(),
        output_indices.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('largest', [True, False])
@pytest.mark.parametrize('sorted_output', [True, False])
def test_topk_largest_sorted(mode, largest, sorted_output):
    """
    Feature: Topk test with different largest and sorted parameters
    Description: Test mint.topk with various largest and sorted combinations
    Expectation: Expect correct results for all parameter combinations
    """
    x = generate_random_input((3, 4, 5), np.float32)
    k = 3

    torch_x = torch.tensor(x)
    expect_values, expect_indices = generate_expect_forward_output(
        torch_x, k, largest=largest, sorted_output=sorted_output)

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_values, output_indices = topk_forward_func(
            ms_x, k, largest=largest, sorted_output=sorted_output)
    else:
        output_values, output_indices = (jit(topk_forward_func,
                                             backend="ms_backend",
                                             jit_level="O0"))(ms_x, k, -1, largest, sorted_output)

    allclose_nparray(
        expect_values.detach().numpy(),
        output_values.asnumpy(),
        equal_nan=True)

    # For sorted=False, indices may differ but values should match
    if sorted_output:
        allclose_nparray(
            expect_indices.detach().numpy(),
            output_indices.asnumpy(),
            equal_nan=True)

    grad = generate_ones_grad(expect_values.shape, expect_values.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, k, -1, largest, sorted_output, torch.tensor(grad))

    if mode == 'pynative':
        output_grad = topk_backward_func(
            ms_x, k, -1, largest, sorted_output)
    else:
        output_grad = (jit(topk_backward_func,
                            backend="ms_backend",
                            jit_level="O0"))(ms_x, k, -1, largest, sorted_output)

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_topk_vmap(mode, batch_size):
    """
    Feature: vmap support for topk operator.
    Description: test topk with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 3, 5), np.float32)
    k = 3

    # For PyTorch, compute each batch element separately
    expect_values_list = []
    expect_indices_list = []
    for i in range(batch_size):
        torch_x_i = torch.tensor(x[i])
        values_i, indices_i = torch.topk(torch_x_i, k)
        expect_values_list.append(values_i.numpy())
        expect_indices_list.append(indices_i.numpy())
    expect_values = np.stack(expect_values_list)
    expect_indices = np.stack(expect_indices_list)

    def vmap_topk(input_x):
        return mint.topk(input_x, k)

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        vmap_func = vmap(vmap_topk, in_axes=0)
    else:
        vmap_func = jit(vmap(vmap_topk, in_axes=0), backend="ms_backend", jit_level="O0")
    output_values, output_indices = vmap_func(ms_x)

    allclose_nparray(expect_values, output_values.asnumpy(), equal_nan=True)
    allclose_nparray(expect_indices, output_indices.asnumpy(), equal_nan=True)

    # Test backward for vmap
    grad = generate_ones_grad(expect_values[0].shape, np.float32)
    expect_grad_list = []
    for i in range(batch_size):
        torch_x_i = torch.tensor(x[i], requires_grad=True)
        values_i, indices_i = torch.topk(torch_x_i, k)
        values_i.backward(torch.tensor(grad))
        expect_grad_list.append(torch_x_i.grad.detach().numpy())
    expect_grad = np.stack(expect_grad_list)

    def forward_fn(x):
        values, indices = vmap_func(x)
        return values.sum()

    def vmap_topk_grad(x):
        return ops.grad(forward_fn, (0,))(x)

    if mode == 'KBK':
        output_grad = jit(vmap_topk_grad,
                           backend="ms_backend",
                           jit_level="O0")(ms_x)
    else:
        output_grad = vmap_topk_grad(ms_x)
    allclose_nparray(
        expect_grad,
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_topk_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.topk functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((3, 4, 5), dtype)
    k = 3

    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        ms_values, ms_indices = mint.topk(ms_x, k)
    else:
        ms_values, ms_indices = (jit(mint.topk,
                                     backend="ms_backend",
                                     jit_level="O0"))(ms_x, k)
    expect_values, expect_indices = generate_expect_forward_output(pt_x, k)
    allclose_nparray(
        expect_values.detach().numpy(),
        ms_values.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_indices.detach().numpy(),
        ms_indices.asnumpy(),
        equal_nan=True)

    grad = generate_ones_grad(expect_values.shape, expect_values.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        pt_x, k, -1, True, True, torch.tensor(grad))

    if mode == 'pynative':
        output_grad = topk_backward_func(ms_x, k)
    else:
        output_grad = (jit(topk_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, k)

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_topk_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.topk and torch_cpu computation results
    Expectation: Expect complete consistency with torch_cpu results
    """
    x = generate_random_input((4, 5, 6), np.float32)
    k = 3

    torch_x = torch.tensor(x)
    expect_values, expect_indices = generate_expect_forward_output(torch_x, k)

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output_values, output_indices = topk_forward_func(ms_x, k)
    else:
        output_values, output_indices = (jit(topk_forward_func,
                                             backend="ms_backend",
                                             jit_level="O0"))(ms_x, k)
    allclose_nparray(
        expect_values.detach().numpy(),
        output_values.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_indices.detach().numpy(),
        output_indices.asnumpy(),
        equal_nan=True)

    grad = generate_ones_grad(expect_values.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, k, -1, True, True, torch.tensor(grad))
    if mode == 'pynative':
        output_grad = topk_backward_func(ms_x, k)
    else:
        output_grad = (jit(topk_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, k)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_topk_large_tensors(mode):
    """
    Feature: Large tensor topk test
    Description: Test mint.topk handling of large tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((50, 100), dtype)
    k = 10

    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    expect_values, expect_indices = generate_expect_forward_output(pt_x, k)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output_values, output_indices = topk_forward_func(ms_x, k)
    else:
        output_values, output_indices = (jit(topk_forward_func,
                                             backend="ms_backend",
                                             jit_level="O0"))(ms_x, k)
    allclose_nparray(
        expect_values.detach().numpy(),
        output_values.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_indices.detach().numpy(),
        output_indices.asnumpy(),
        equal_nan=True)

    if needs_backward(dtype):
        grad = generate_ones_grad(expect_values.shape, dtype)
        expect_grad = generate_expect_backward_output(
            pt_x, k, -1, True, True, torch.tensor(grad))
        if mode == 'pynative':
            output_grad = topk_backward_func(ms_x, k)
        else:
            output_grad = (jit(topk_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x, k)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', [
    'inf',
    'nan',
    'zero',
    'large',
    'small',
    'negative'
])
def test_topk_special_values(mode, special_type):
    """
    Feature: special value handling for topk operator.
    Description: test topk with inf, nan, zero, large, small, and negative values.
    Expectation: results match PyTorch implementation.
    """
    x = generate_special_input((3, 4, 5), np.float32, special_type)
    k = 3

    torch_x = torch.tensor(x)
    expect_values, expect_indices = generate_expect_forward_output(torch_x, k)

    grad = generate_ones_grad(expect_values.shape, expect_values.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, k, -1, True, True, torch.tensor(grad))

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_values, output_indices = topk_forward_func(ms_x, k)
        output_grad = topk_backward_func(ms_x, k)
    else:
        output_values, output_indices = (jit(topk_forward_func,
                                             backend="ms_backend",
                                             jit_level="O0"))(ms_x, k)
        output_grad = (jit(topk_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, k)

    allclose_nparray(
        expect_values.detach().numpy(),
        output_values.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_indices.detach().numpy(),
        output_indices.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_topk_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.topk backward propagation is single operator implementation
    Expectation: Expect correct results
    """
    x = generate_random_input((3, 4, 5), np.float32)
    k = 3

    torch_x = torch.tensor(x)
    expect_values, expect_indices = generate_expect_forward_output(torch_x, k)

    grad = generate_ones_grad(expect_values.shape, expect_values.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, k, -1, True, True, torch.tensor(grad))

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_values, output_indices = topk_forward_func(ms_x, k)
        output_grad = topk_backward_func(ms_x, k)
    else:
        output_values, output_indices = (jit(topk_forward_func,
                                             backend="ms_backend",
                                             jit_level="O0"))(ms_x, k)
        output_grad = (jit(topk_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, k)

    allclose_nparray(
        expect_values.detach().numpy(),
        output_values.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_indices.detach().numpy(),
        output_indices.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_topk_k_equals_dim_size(mode):
    """
    Feature: Topk with k equals to dimension size
    Description: Test mint.topk when k equals the size of the dimension
    Expectation: Expect correct results
    """
    x = generate_random_input((3, 4, 5), np.float32)
    k = 5  # equals to the last dimension size

    torch_x = torch.tensor(x)
    expect_values, expect_indices = generate_expect_forward_output(torch_x, k)

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_values, output_indices = topk_forward_func(ms_x, k)
    else:
        output_values, output_indices = (jit(topk_forward_func,
                                             backend="ms_backend",
                                             jit_level="O0"))(ms_x, k)

    allclose_nparray(
        expect_values.detach().numpy(),
        output_values.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_indices.detach().numpy(),
        output_indices.asnumpy(),
        equal_nan=True)

    grad = generate_ones_grad(expect_values.shape, expect_values.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, k, -1, True, True, torch.tensor(grad))

    if mode == 'pynative':
        output_grad = topk_backward_func(ms_x, k)
    else:
        output_grad = (jit(topk_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, k)

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_topk_k_equals_one(mode):
    """
    Feature: Topk with k=1
    Description: Test mint.topk when k equals 1 (equivalent to max/min)
    Expectation: Expect correct results
    """
    x = generate_random_input((3, 4, 5), np.float32)
    k = 1

    torch_x = torch.tensor(x)
    expect_values, expect_indices = generate_expect_forward_output(torch_x, k)

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_values, output_indices = topk_forward_func(ms_x, k)
    else:
        output_values, output_indices = (jit(topk_forward_func,
                                             backend="ms_backend",
                                             jit_level="O0"))(ms_x, k)

    allclose_nparray(
        expect_values.detach().numpy(),
        output_values.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_indices.detach().numpy(),
        output_indices.asnumpy(),
        equal_nan=True)

    grad = generate_ones_grad(expect_values.shape, expect_values.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, k, -1, True, True, torch.tensor(grad))

    if mode == 'pynative':
        output_grad = topk_backward_func(ms_x, k)
    else:
        output_grad = (jit(topk_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, k)

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_topk_non_contiguous(mode):
    """
    Feature: non-contiguous input support for topk operator.
    Description: test topk with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    k = 2

    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    # Forward test
    expect_values, expect_indices = generate_expect_forward_output(pt_x, k)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_values, output_indices = topk_forward_func(ms_x, k)
    else:
        output_values, output_indices = (jit(topk_forward_func,
                                             backend="ms_backend",
                                             jit_level="O0"))(ms_x, k)
    allclose_nparray(
        expect_values.detach().numpy(),
        output_values.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_indices.detach().numpy(),
        output_indices.asnumpy(),
        equal_nan=True)

    # Backward test
    grad = generate_ones_grad(expect_values.shape, dtype)
    expect_grad = generate_expect_backward_output(
        pt_x, k, -1, True, True, torch.tensor(grad))
    if mode == 'pynative':
        output_grad = topk_backward_func(ms_x, k)
    else:
        output_grad = (jit(topk_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, k)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_topk_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for topk operator.
    Description: test topk with dynamic dimensions and optional dynamic rank inputs.
    Expectation: results match PyTorch implementation and output shape is correct.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Basic dynamic shape combinations
    base_shapes = [
        (None, 3, 5),
        (5, None, 4),
        (None, None, 6),
        (2, None, 4, 5),
        (3, None, 2, None, 5)
    ]

    if has_dynamic_rank:
        base_shapes.extend([
            (None, 8),
            (3, None, None, 5),
            (None, None, None, 6)
        ])

    for dynamic_shape in base_shapes:
        # Generate concrete shape from dynamic shape template
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(2, 6))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)

        # Generate input data
        x = generate_random_input(concrete_shape, np.float32)
        k = min(3, concrete_shape[-1])  # k cannot exceed last dimension

        # PyTorch reference
        torch_x = torch.tensor(x)
        expect_values, expect_indices = generate_expect_forward_output(
            torch_x, k)

        # MindSpore test
        ms_x = ms.Tensor(x)

        if mode == 'pynative':
            output_values, output_indices = topk_forward_func(ms_x, k)
        else:
            output_values, output_indices = (jit(topk_forward_func,
                                                 backend="ms_backend",
                                                 jit_level="O0"))(ms_x, k)

        allclose_nparray(
            expect_values.detach().numpy(),
            output_values.asnumpy(),
            equal_nan=True)
        allclose_nparray(
            expect_indices.detach().numpy(),
            output_indices.asnumpy(),
            equal_nan=True)
        assert output_values.shape == expect_values.shape, \
            f"Output shape mismatch: expected {expect_values.shape}, got {output_values.shape}"

        # Test backward for dynamic shapes
        grad = generate_ones_grad(
            expect_values.shape,
            expect_values.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, k, -1, True, True, torch.tensor(grad))

        if mode == 'pynative':
            output_grad = topk_backward_func(ms_x, k)
        else:
            output_grad = (jit(topk_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x, k)

        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)
        assert output_grad.shape == concrete_shape, \
            f"Gradient shape mismatch: expected {concrete_shape}, got {output_grad.shape}"
