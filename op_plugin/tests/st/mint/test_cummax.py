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
""" cummax op test case """
# pylint: disable=unused-variable
# pylint: disable=W0622
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward
import torch

np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate test data."""
    if np.issubdtype(dtype, np.integer):
        # For integer types, use random integers
        return np.random.randint(-10, 10, shape).astype(dtype)
    return np.random.randn(*shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, dim):
    """Generate expected PyTorch output."""
    return torch.cummax(x, dim)


def generate_expect_backward_output(x, grad, dim):
    """Generate expected PyTorch gradient."""
    if x.is_leaf:
        x.requires_grad_(True)
    else:
        if not x.requires_grad:
            x = x.detach().clone()
            x.requires_grad_(True)
        x.retain_grad()
    out, _ = torch.cummax(x, dim)
    out.backward(grad)
    return x.grad


def cummax_forward_func(x, dim):
    """MindSpore forward function wrapper."""
    return mint.cummax(x, dim)


def cummax_backward_func(x, dim):
    """MindSpore backward (grad) function wrapper."""
    def forward(x):
        """Helper function."""
        values, _ = cummax_forward_func(x, dim)
        return values
    return ops.grad(forward, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cummax_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function cummax.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    dim = np.random.randint(0, 3, dtype=np.int64)

    expect_values, expect_indices = generate_expect_forward_output(torch.Tensor(x), dim.item())

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_values, output_indices = cummax_forward_func(ms.Tensor(x), dim.item())
    else:
        output_values, output_indices = (jit(cummax_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), dim.item())

    allclose_nparray(expect_values.detach().numpy(), output_values.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_indices.detach().numpy(), output_indices.asnumpy(),
                     equal_nan=True)

    # Backward test
    grad = generate_ones_grad(expect_values.shape, expect_values.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad), dim.item())
    if mode == 'pynative':
        output_grad = cummax_backward_func(ms.Tensor(x), dim.item())
    else:
        output_grad = (jit(cummax_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), dim.item())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype_str', ['float32', 'float64', 'bfloat16',
    'int32', 'int64',
    'bool'
])
def test_cummax_dtype_coverage(mode, dtype_str):
    """
    Feature: dtype coverage for cummax operator.
    Description: test cummax with various dtypes (aligned with PyTorch OpInfo: all_types_and(bool, half, bfloat16)).
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Map dtype string to numpy and torch types
    dtype_map = {
        'float32': (np.float32, torch.float32, ms.float32),
        'float64': (np.float64, torch.float64, ms.float64),
        'bfloat16': (np.float32, torch.bfloat16, ms.bfloat16),
        'int32': (np.int32, torch.int32, ms.int32),
        'int64': (np.int64, torch.int64, ms.int64),
        'bool': (np.bool_, torch.bool, ms.bool_)
    }

    np_dtype, torch_dtype, ms_dtype = dtype_map[dtype_str]

    # Generate appropriate input data based on dtype
    if dtype_str == 'bool':
        # For bool, use boolean values
        x = np.random.choice([True, False], size=(2, 3, 4)).astype(np_dtype)
    elif dtype_str == 'bfloat16':
        # For bfloat16, generate float32 data first
        x = generate_random_input((2, 3, 4), np.float32)
    elif dtype_str == 'float16':
        # For float16, generate float32 first then convert
        x = generate_random_input((2, 3, 4), np.float32).astype(np_dtype)
    else:
        x = generate_random_input((2, 3, 4), np_dtype)

    dim = 1
    torch_x = torch.tensor(x, dtype=torch_dtype)
    expect_values, expect_indices = generate_expect_forward_output(torch_x, dim)

    ms_x = ms.Tensor(x, dtype=ms_dtype)

    if mode == 'pynative':
        output_values, output_indices = cummax_forward_func(ms_x, dim)
    else:
        output_values, output_indices = (jit(cummax_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim)

    # Convert bfloat16 to float32 for comparison
    if dtype_str == 'bfloat16':
        expect_values = expect_values.to(torch.float32)
        output_values = output_values.astype(ms.float32)

    allclose_nparray(expect_values.detach().numpy(), output_values.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_indices.detach().numpy(), output_indices.asnumpy(),
                     equal_nan=True)

    # Backward test: only meaningful for dtypes that support gradients
    if needs_backward(np_dtype):
        grad = generate_ones_grad(expect_values.shape, expect_values.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, torch.tensor(grad, dtype=torch_dtype), dim)

        if dtype_str == 'bfloat16':
            # For bfloat16, compare gradients in float32
            expect_grad = expect_grad.to(torch.float32)

        if mode == 'pynative':
            output_grad = cummax_backward_func(ms_x, dim)
        else:
            output_grad = (jit(cummax_backward_func, backend="ms_backend",
                               jit_level="O0"))(ms_x, dim)

        if dtype_str == 'bfloat16':
            output_grad = output_grad.astype(ms.float32)

        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dim', [0, 1, 2, -1, -2])
def test_cummax_different_dims(mode, dim):
    """
    Feature: dim parameter coverage for cummax operator.
    Description: test cummax with different dimensions.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect_values, expect_indices = generate_expect_forward_output(torch_x, dim)

    if mode == 'pynative':
        output_values, output_indices = cummax_forward_func(ms.Tensor(x), dim)
    else:
        output_values, output_indices = (jit(cummax_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), dim)

    allclose_nparray(expect_values.detach().numpy(), output_values.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_indices.detach().numpy(), output_indices.asnumpy(),
                     equal_nan=True)

    # Backward test
    grad = generate_ones_grad(expect_values.shape, expect_values.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, torch.tensor(grad, dtype=torch.float32), dim)
    if mode == 'pynative':
        output_grad = cummax_backward_func(ms.Tensor(x), dim)
    else:
        output_grad = (jit(cummax_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), dim)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape,dim', [
    ((5,), 0),                      # 1D
    ((3, 4), 0),                    # 2D
    ((2, 3, 4), 1),                 # 3D
    ((2, 2, 3, 4), 2),              # 4D
    ((2, 2, 2, 3, 4), 3),           # 5D
    ((2, 1, 2, 2, 3, 4), 4),        # 6D
    ((1, 2, 1, 2, 2, 3, 4), 5),     # 7D
    ((2, 1, 2, 1, 2, 2, 3, 4), 6),  # 8D
])
def test_cummax_dimensions(mode, shape, dim):
    """
    Feature: dimension coverage for cummax operator.
    Description: test cummax with different input dimensions.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect_values, expect_indices = generate_expect_forward_output(torch_x, dim)

    if mode == 'pynative':
        output_values, output_indices = cummax_forward_func(ms.Tensor(x), dim)
    else:
        output_values, output_indices = (jit(cummax_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), dim)

    allclose_nparray(expect_values.detach().numpy(), output_values.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_indices.detach().numpy(), output_indices.asnumpy(),
                     equal_nan=True)

    # Backward test
    grad = generate_ones_grad(expect_values.shape, expect_values.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, torch.tensor(grad, dtype=torch.float32), dim)
    if mode == 'pynative':
        output_grad = cummax_backward_func(ms.Tensor(x), dim)
    else:
        output_grad = (jit(cummax_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), dim)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cummax_special_values(mode):
    """
    Feature: special value handling for cummax operator.
    Description: test cummax with zero vectors, large values, inf and nan.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Test 1: zero vectors
    x = np.zeros((5, 3), dtype=np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect_values, expect_indices = generate_expect_forward_output(torch_x, dim=-1)

    if mode == 'pynative':
        output_values, output_indices = cummax_forward_func(ms.Tensor(x), dim=-1)
    else:
        output_values, output_indices = (jit(cummax_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), dim=-1)

    allclose_nparray(expect_values.detach().numpy(), output_values.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_indices.detach().numpy(), output_indices.asnumpy(),
                     equal_nan=True)

    # Test 2: large values
    x = generate_random_input((10, 3), np.float32) * 1000.0
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect_values, expect_indices = generate_expect_forward_output(torch_x, dim=-1)

    if mode == 'pynative':
        output_values, output_indices = cummax_forward_func(ms.Tensor(x), dim=-1)
    else:
        output_values, output_indices = (jit(cummax_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), dim=-1)

    allclose_nparray(expect_values.detach().numpy(), output_values.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_indices.detach().numpy(), output_indices.asnumpy(),
                     equal_nan=True)

    # Test 3: inf
    x_inf = np.array([[1.0, np.inf, 3.0]], dtype=np.float32)
    torch_x = torch.tensor(x_inf, dtype=torch.float32)
    expect_values, expect_indices = generate_expect_forward_output(torch_x, dim=-1)

    if mode == 'pynative':
        output_values, output_indices = cummax_forward_func(ms.Tensor(x_inf), dim=-1)
    else:
        output_values, output_indices = (jit(cummax_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x_inf), dim=-1)

    allclose_nparray(expect_values.detach().numpy(), output_values.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_indices.detach().numpy(), output_indices.asnumpy(),
                     equal_nan=True)

    # Test 4: nan
    x_nan = np.array([[np.nan, 2.0, 3.0]], dtype=np.float32)
    torch_x = torch.tensor(x_nan, dtype=torch.float32)
    expect_values, expect_indices = generate_expect_forward_output(torch_x, dim=-1)

    if mode == 'pynative':
        output_values, output_indices = cummax_forward_func(ms.Tensor(x_nan), dim=-1)
    else:
        output_values, output_indices = (jit(cummax_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x_nan), dim=-1)

    allclose_nparray(expect_values.detach().numpy(), output_values.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_indices.detach().numpy(), output_indices.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cummax_non_contiguous(mode):
    """
    Feature: non-contiguous input support for cummax operator.
    Description: test cummax with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    pt_x_base = torch.tensor(x, requires_grad=True, dtype=torch.float32)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    dim = 0
    # Forward test
    expect_values, expect_indices = generate_expect_forward_output(pt_x, dim)
    if mode == 'pynative':
        output_values, output_indices = cummax_forward_func(ms_x, dim)
    else:
        output_values, output_indices = (jit(cummax_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim)
    allclose_nparray(expect_values.detach().numpy(), output_values.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_indices.detach().numpy(), output_indices.asnumpy(),
                     equal_nan=True)

    # Backward test
    grad = generate_ones_grad(expect_values.shape, dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(pt_x, torch_grad, dim)
    if mode == 'pynative':
        output_grad = cummax_backward_func(ms_x, dim)
    else:
        output_grad = (jit(cummax_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x, dim)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cummax_empty_tensor(mode):
    """
    Feature: empty tensor support for cummax operator.
    Description: test cummax with empty tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Test empty tensors
    test_cases = [
        ((0,), 0),  # 1D empty
        ((0, 3), 0),  # Empty on dim 0
        ((2, 0), 1),  # Empty on dim 1
        ((0, 3, 4), 0),  # 3D empty on dim 0
    ]

    for shape, dim in test_cases:
        x = generate_random_input(shape, np.float32)
        torch_x = torch.tensor(x, requires_grad=True, dtype=torch.float32)
        # Forward test
        expect_values, expect_indices = generate_expect_forward_output(torch_x, dim)

        if mode == 'pynative':
            output_values, output_indices = cummax_forward_func(ms.Tensor(x), dim)
        else:
            output_values, output_indices = (jit(cummax_forward_func, backend="ms_backend",
                          jit_level="O0"))(ms.Tensor(x), dim)

        assert output_values.shape == expect_values.shape
        assert output_indices.shape == expect_indices.shape
        allclose_nparray(expect_values.detach().numpy(), output_values.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_indices.detach().numpy(), output_indices.asnumpy(),
                         equal_nan=True)

        # Backward test
        grad = generate_ones_grad(expect_values.shape, np.float32)
        torch_grad = torch.tensor(grad, dtype=torch.float32)
        expect_grad = generate_expect_backward_output(torch_x, torch_grad, dim)
        if mode == 'pynative':
            output_grad = cummax_backward_func(ms.Tensor(x), dim)
        else:
            output_grad = (jit(cummax_backward_func, backend="ms_backend",
                               jit_level="O0"))(ms.Tensor(x), dim)
        allclose_nparray(expect_grad.detach().numpy(),
                         output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_cummax_vmap(mode, batch_size):
    """
    Feature: vmap support for cummax operator.
    Description: test cummax with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 2, 3), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    dim = 1
    # For vmap, batch is at dim 0, so we need to adjust dim by +1 when computing with torch
    result = torch.vmap(lambda x: torch.cummax(x, dim=dim))(torch_x)
    expect_values = result.values
    expect_indices = result.indices

    def cummax_forward_vmap(x, dim):
        """Helper function."""
        return cummax_forward_func(x, dim)

    vmap_cummax = vmap(
        cummax_forward_vmap,
        in_axes=(0, None),
        out_axes=0,
    )
    if mode == 'KBK':
        vmap_cummax = jit(vmap_cummax, backend="ms_backend", jit_level="O0")
    ms_x = ms.Tensor(x)
    output_values, output_indices = vmap_cummax(ms_x, dim)
    allclose_nparray(expect_values.detach().numpy(), output_values.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_indices.detach().numpy(), output_indices.asnumpy(),
                     equal_nan=True)

    grad = generate_ones_grad(expect_values.shape, expect_values.numpy().dtype)
    # For vmap, batch is at dim 0, so we need to adjust dim by +1 when computing gradient
    expect_grad = generate_expect_backward_output(
        torch_x,
        torch.tensor(grad, dtype=torch.float32),
        dim=dim + 1,
    )

    def forward_fn(x):
        """Helper function."""
        values, _ = vmap_cummax(x, dim)
        return values.sum()

    def vmap_cummax_grad(x):
        """Helper function."""
        return ops.grad(forward_fn, (0,))(x)

    if mode == 'KBK':
        vmap_cummax_grad = jit(vmap_cummax_grad, backend="ms_backend", jit_level="O0")
    output_grad = vmap_cummax_grad(ms_x)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_cummax_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for cummax operator.
    Description: test cummax with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation and shape info is correctly handled.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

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
        # Generate concrete shape from dynamic shape
        concrete_shape = tuple(
            np.random.randint(1, 11) if dim is None else dim
            for dim in dynamic_shape
        )

        # Choose a valid dim based on the concrete shape
        # For 1D, dim must be 0; for higher dims, choose a valid dim
        if len(concrete_shape) == 1:
            dim = 0
        else:
            dim = np.random.randint(0, len(concrete_shape))

        # Forward test
        x_np = generate_random_input(concrete_shape, np.float32)
        torch_x = torch.tensor(x_np, dtype=torch.float32)
        expect_values, expect_indices = generate_expect_forward_output(torch_x, dim)

        ms_x = ms.Tensor(x_np)
        if mode == 'pynative':
            output_values, output_indices = cummax_forward_func(ms_x, dim)
        else:
            output_values, output_indices = (jit(cummax_forward_func, backend="ms_backend",
                                  jit_level="O0"))(ms_x, dim)

        allclose_nparray(expect_values.detach().numpy(), output_values.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_indices.detach().numpy(), output_indices.asnumpy(),
                         equal_nan=True)
        assert output_values.shape == concrete_shape, \
            f"Output values shape mismatch: expected {concrete_shape}, got {output_values.shape}"
        assert output_indices.shape == concrete_shape, \
            f"Output indices shape mismatch: expected {concrete_shape}, got {output_indices.shape}"

        # Backward test
        grad = generate_ones_grad(concrete_shape, np.float32)
        torch_grad = torch.tensor(grad, dtype=torch.float32)
        expect_grad = generate_expect_backward_output(torch_x, torch_grad, dim)

        if mode == 'pynative':
            output_grad = cummax_backward_func(ms_x, dim)
        else:
            output_grad = (jit(cummax_backward_func, backend="ms_backend",
                               jit_level="O0"))(ms_x, dim)

        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                         equal_nan=True)
        assert output_grad.shape == concrete_shape, \
            f"Gradient shape mismatch: expected {concrete_shape}, got {output_grad.shape}"

    # Test special values with dynamic shape
    special_types = ["zero", "large"]
    for special_type in special_types:
        concrete_shape = (np.random.randint(1, 11),)
        if special_type == "zero":
            x_np = np.zeros(concrete_shape, dtype=np.float32)
        elif special_type == "large":
            x_np = generate_random_input(concrete_shape, np.float32) * 1000.0

        torch_x = torch.tensor(x_np, dtype=torch.float32)
        dim = 0
        expect_values, expect_indices = generate_expect_forward_output(torch_x, dim)

        ms_x = ms.Tensor(x_np)
        if mode == 'pynative':
            output_values, output_indices = cummax_forward_func(ms_x, dim)
        else:
            output_values, output_indices = (jit(cummax_forward_func, backend="ms_backend",
                                  jit_level="O0"))(ms_x, dim)

        allclose_nparray(expect_values.detach().numpy(), output_values.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_indices.detach().numpy(), output_indices.asnumpy(),
                         equal_nan=True)
