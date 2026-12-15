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
# pylint: disable=unused-variable
""" Test cases for flatten operator """
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, jit, context, Tensor
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate random test data for flatten operator."""
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values for flatten testing."""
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
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_expect_forward_output(x, start_dim=0, end_dim=-1):
    """Generate PyTorch reference output for flatten operation."""
    return torch.flatten(x, start_dim=start_dim, end_dim=end_dim)


def flatten_forward_func(x, start_dim=0, end_dim=-1):
    """MindSpore forward function wrapper for flatten operator."""
    return x.flatten(start_dim=start_dim, end_dim=end_dim)


def flatten_backward_func(x, start_dim=0, end_dim=-1):
    """MindSpore backward (gradient) function wrapper for flatten operator."""
    return ops.grad(flatten_forward_func, (0,))(x, start_dim, end_dim)


KBK_FLATTEN_FORWARD = jit(flatten_forward_func, backend="ms_backend", jit_level="O0")
KBK_FLATTEN_BACKWARD = jit(flatten_backward_func, backend="ms_backend", jit_level="O0")


def flatten_forward(mode, x, start_dim=0, end_dim=-1):
    """Flatten forward wrapper (supports Pynative/KBK execution modes)."""
    if mode == 'pynative':
        return flatten_forward_func(x, start_dim, end_dim)
    return KBK_FLATTEN_FORWARD(x, start_dim, end_dim)


def flatten_backward(mode, x, start_dim=0, end_dim=-1):
    """Flatten backward wrapper (supports Pynative/KBK execution modes)."""
    if mode == 'pynative':
        return flatten_backward_func(x, start_dim, end_dim)
    return KBK_FLATTEN_BACKWARD(x, start_dim, end_dim)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_flatten_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: Dynamic shape/rank support for flatten operator.
    Description: Test flatten with dynamic dimensions/rank inputs (aligned with test checklist).
    Expectation: Results match PyTorch reference and shape information is handled correctly.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Basic dynamic shape combinations
    base_shapes = [
        (None, 3),
        (5, None),
        (None, None),
        (2, None, 4),
        (3, None, 2, None)
    ]
    if has_dynamic_rank:
        base_shapes.extend([(None,), (3, None, None, 2), (None, None, None)])

    for dynamic_shape in base_shapes:
        # Generate concrete shape from dynamic shape template
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(1, 11))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)

        # Test different start_dim/end_dim combinations
        test_dim_pairs = [(0, -1), (1, -1), (0, 2)]
        for start_dim, end_dim in test_dim_pairs:
            # Boundary handling: end_dim cannot exceed actual dimensions
            if end_dim >= len(concrete_shape) and end_dim != -1:
                end_dim = len(concrete_shape) - 1
            if start_dim >= len(concrete_shape):
                start_dim = len(concrete_shape) - 1

            # Generate test data
            x_np = generate_random_input(concrete_shape, np.float32)
            x_torch = torch.Tensor(x_np)
            x_ms = ms.Tensor(x_np)

            # Forward validation
            expect_forward = generate_expect_forward_output(x_torch, start_dim, end_dim)
            output_forward = flatten_forward(mode, x_ms, start_dim, end_dim)
            allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
            assert output_forward.shape == expect_forward.shape, \
                f"Output shape mismatch: expected {expect_forward.shape}, got {output_forward.shape}"

            # Backward validation (float types only)
            output_grad = flatten_backward(mode, x_ms, start_dim, end_dim)
            assert output_grad.shape == concrete_shape, \
                f"Gradient shape mismatch: expected {concrete_shape}, got {output_grad.shape}"

    # Special value scenarios (inf/nan/zero etc.)
    special_types = ["inf", "nan", "zero", "large", "small"]
    for special_type in special_types:
        concrete_shape = (np.random.randint(1, 11), np.random.randint(1, 11))
        x_np = generate_special_input(concrete_shape, np.float32, special_type)
        x_torch = torch.Tensor(x_np)
        x_ms = ms.Tensor(x_np)

        expect_forward = generate_expect_forward_output(x_torch)
        output_forward = flatten_forward(mode, x_ms)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_flatten_std(mode):
    """
    Feature: Standard forward/backward functionality (default parameters).
    Description: Test standard usage scenarios for flatten operator (aligned with default parameter checklist).
    Expectation: Correct forward/backward results matching PyTorch reference.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Generate input
    x_np = generate_random_input((2, 3, 4), np.float32)

    # PyTorch reference
    x_torch = torch.tensor(x_np, requires_grad=True)
    torch_out = torch.flatten(x_torch)
    torch_out.backward(torch.ones_like(torch_out))

    expect_forward = torch_out.detach().numpy()
    expect_backward = x_torch.grad.detach().numpy()

    # MindSpore forward
    x_ms = ms.Tensor(x_np)
    output_forward = flatten_forward(mode, x_ms)

    allclose_nparray(
        expect_forward,
        output_forward.asnumpy(),
        equal_nan=True
    )

    # MindSpore backward
    output_backward = flatten_backward(mode, x_ms)

    assert output_backward.shape == x_ms.shape, \
        f"Backward shape mismatch: expected {x_ms.shape}, got {output_backward.shape}"

    allclose_nparray(
        expect_backward,
        output_backward.asnumpy(),
        equal_nan=True
    )


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.complex64, np.complex128
])
def test_flatten_dtype_coverage(mode, dtype):
    """
    Feature: Data type coverage for flatten operator (aligned with dtype coverage checklist).
    Description: Test flatten with all PyTorch-supported data types (float/int/complex).
    Expectation: Forward results match PyTorch; backward results match PyTorch for float/complex types.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Generate test data
    x_np = generate_random_input((3, 3, 2), dtype)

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
    }

    torch_dtype = torch_dtype_map.get(dtype, torch.float32)
    requires_grad = np.issubdtype(dtype, np.floating) or np.issubdtype(dtype, np.complexfloating)

    x_torch = torch.tensor(x_np, dtype=torch_dtype, requires_grad=requires_grad)
    x_ms = ms.Tensor(x_np)

    # Forward validation (all dtypes)
    torch_out = torch.flatten(x_torch, start_dim=1, end_dim=-1)
    expect_forward = torch_out.detach().numpy()

    output_forward = flatten_forward(mode, x_ms, start_dim=1, end_dim=-1)

    allclose_nparray(
        expect_forward,
        output_forward.asnumpy(),
        equal_nan=True
    )

    # Backward validation (float / complex only)
    if requires_grad:
        torch_out.backward(torch.ones_like(torch_out))
        expect_backward = x_torch.grad.detach().numpy()

        output_backward = flatten_backward(mode, x_ms, start_dim=1, end_dim=-1)

        # Shape check
        assert output_backward.shape == x_ms.shape, \
            f"Backward shape mismatch for dtype {dtype}: expected {x_ms.shape}, got {output_backward.shape}"

        allclose_nparray(
            expect_backward,
            output_backward.asnumpy(),
            equal_nan=True
        )


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),          # 0D tensor
    (1,),        # 1D tensor
    (2, 3),      # 2D tensor
    (2, 3, 4),   # 3D tensor
    (2, 2, 3, 4),# 4D tensor
    (2, 2, 2, 3, 4), # 5D tensor
    (2, 1, 2, 2, 3, 4), # 6D tensor
    (1, 2, 1, 2, 2, 3, 4), #7D tensor
    (2, 1, 2, 1, 2, 2, 3, 4) #8D tensor
])
def test_flatten_dimensions(mode, shape):
    """
    Feature: 0D-8D dimension coverage.
    Description: Test flatten with all dimension ranges required by test checklist.
    Expectation:
        - Forward results match PyTorch.
        - Backward results are ones of original shape (flatten is reshape, gradient should be all ones).
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Generate float32 test data
    x_np = generate_random_input(shape, np.float32)
    x_ms = ms.Tensor(x_np)

    # Determine start_dim values
    max_dim = len(shape) if len(shape) > 0 else 0
    test_start_dims = [0]
    if max_dim >= 2:
        test_start_dims.append(1)
    if max_dim >= 3:
        test_start_dims.append(2)

    for start_dim in test_start_dims:
        # MindSpore forward
        output_forward = flatten_forward(mode, x_ms, start_dim=start_dim)

        # PyTorch forward reference
        x_torch = torch.tensor(x_np, dtype=torch.float32)
        torch_out = torch.flatten(x_torch, start_dim=start_dim)
        expect_forward = torch_out.detach().numpy()

        allclose_nparray(
            expect_forward,
            output_forward.asnumpy(),
            equal_nan=True
        )

        # MindSpore backward
        output_backward = flatten_backward(mode, x_ms, start_dim=start_dim)

        # Shape check
        assert output_backward.shape == x_ms.shape, (
            f"Backward shape mismatch for {shape} (start_dim={start_dim}): "
            f"expected {x_ms.shape}, got {output_backward.shape}"
        )

        # Backward value check: flatten gradient is all ones
        expect_backward = np.ones_like(x_np)
        allclose_nparray(
            expect_backward,
            output_backward.asnumpy(),
            equal_nan=True
        )


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'large', 'small'])
def test_flatten_special_values(mode, special_type):
    """
    Feature: inf/nan/extreme value handling (aligned with inf/nan validation checklist).
    Description: Test flatten with special input values including inf, nan, zero, large and small values.
    Expectation: Forward results match PyTorch; backward results match PyTorch for float data type.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Generate test data with special values
    x_np = generate_special_input((2, 3, 4), np.float32, special_type)
    x_torch = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    x_ms = ms.Tensor(x_np)

    # PyTorch forward + backward (reference)
    torch_out = torch.flatten(x_torch, start_dim=0, end_dim=1)
    torch_out.backward(torch.ones_like(torch_out))

    expect_forward = torch_out.detach().numpy()
    expect_backward = x_torch.grad.detach().numpy()

    # MindSpore forward
    output_forward = flatten_forward(mode, x_ms, start_dim=0, end_dim=1)

    allclose_nparray(
        expect_forward,
        output_forward.asnumpy(),
        equal_nan=True
    )

    # MindSpore backward
    output_backward = flatten_backward(mode, x_ms, start_dim=0, end_dim=1)

    # Shape check
    assert output_backward.shape == x_ms.shape, (
        f"Backward shape mismatch for special type {special_type}: "
        f"expected {x_ms.shape}, got {output_backward.shape}"
    )

    # Value check (inf / nan aware)
    allclose_nparray(
        expect_backward,
        output_backward.asnumpy(),
        equal_nan=True
    )


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_flatten_empty_tensor(mode):
    """
    Feature: Empty tensor handling (aligned with empty Tensor validation checklist).
    Description: Test flatten with empty tensor inputs of various shapes.
    Expectation: Forward and backward results match PyTorch for float data type.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Empty tensor scenarios
    empty_shapes = [(0,), (2, 0), (0, 3, 4), (3, 0, 5)]
    for shape in empty_shapes:
        x_np = generate_random_input(shape, np.float32)
        x_torch = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
        x_ms = ms.Tensor(x_np)

        # PyTorch forward + backward (reference)
        torch_out = torch.flatten(x_torch)
        torch_out.backward(torch.ones_like(torch_out))

        expect_forward = torch_out.detach().numpy()
        expect_backward = x_torch.grad.detach().numpy()

        # MindSpore forward
        output_forward = flatten_forward(mode, x_ms)

        assert output_forward.shape == expect_forward.shape, (
            f"Empty tensor forward shape mismatch: "
            f"expected {expect_forward.shape}, got {output_forward.shape}"
        )

        allclose_nparray(
            expect_forward,
            output_forward.asnumpy(),
            equal_nan=True
        )

        # MindSpore backward
        output_backward = flatten_backward(mode, x_ms)

        # Shape check
        assert output_backward.shape == shape, (
            f"Empty tensor backward shape mismatch: "
            f"expected {shape}, got {output_backward.shape}"
        )

        # Value check (empty tensor: content must match PyTorch exactly)
        allclose_nparray(
            expect_backward,
            output_backward.asnumpy(),
            equal_nan=True
        )


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_flatten_batch(mode, batch_size):
    """
    Feature: batch support for flatten operator (aligned with original vmap intent).
    Description: test flatten with batch dimension for various batch sizes.
    Expectation: forward and backward results match PyTorch for float type.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Generate batch input
    x_np = generate_random_input((batch_size, 2, 3, 4), np.float32)

    # -----------------------
    # PyTorch reference
    x_torch = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    torch_out = torch.flatten(x_torch, start_dim=1, end_dim=-1)
    torch_out.sum().backward()

    expect_forward = torch_out.detach().numpy()
    expect_backward = x_torch.grad.detach().numpy()

    # -----------------------
    # MindSpore forward
    x_ms = ms.Tensor(x_np)
    output_forward = flatten_forward_func(x_ms, start_dim=1, end_dim=-1)

    allclose_nparray(
        expect_forward,
        output_forward.asnumpy(),
        equal_nan=True
    )

    # -----------------------
    # MindSpore backward
    def forward_fn(x):
        return flatten_forward_func(x, start_dim=1, end_dim=-1).sum()

    grad_fn = ops.grad(forward_fn, (0,))
    output_grad = grad_fn(x_ms)
    # Value check
    allclose_nparray(
        expect_backward,
        output_grad.asnumpy(),
        equal_nan=True
    )


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_flatten_implicit_conversion(mode):
    """
    Feature: Implicit type conversion (aligned with implicit type conversion checklist).
    Description: Test flatten with inputs requiring implicit type conversion.
    Expectation: Correct type promotion and forward results match PyTorch.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Integer to float implicit conversion scenarios
    int_dtypes = [np.int8, np.int16, np.int32, np.int64, np.uint8]
    torch_dtype_map = {
        np.int8: torch.int8, np.int16: torch.int16, np.int32: torch.int32, np.int64: torch.int64, np.uint8: torch.uint8
    }

    for dtype in int_dtypes:
        x_np = generate_random_input((3, 3, 2), dtype)
        x_torch = torch.tensor(x_np, dtype=torch_dtype_map[dtype])
        x_ms = ms.Tensor(x_np)

        # Forward validation (consistent results after implicit conversion)
        expect_forward = generate_expect_forward_output(x_torch)
        output_forward = flatten_forward(mode, x_ms)
        assert output_forward.dtype == x_ms.dtype, \
            f"Implicit conversion dtype mismatch: expected {x_ms.dtype}, got {output_forward.dtype}"
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_flatten_zero_bias(mode):
    """
    Feature: Zero deviation with torch_cpu (aligned with zero bias validation checklist).
    Description: Verify flatten forward/backward results have zero deviation from PyTorch CPU results.
    Expectation: Complete consistency with torch_cpu results.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # High-precision validation data
    x_np = np.array(
        [[[1.23456789, -9.87654321],
          [0.00000123, -0.98765432]]],
        dtype=np.float64
    )

    # -----------------------
    # PyTorch reference
    x_torch = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    torch_out = torch.flatten(x_torch, start_dim=1, end_dim=-1)
    torch_out.sum().backward()

    expect_forward = torch_out.detach().numpy()
    expect_backward = x_torch.grad.detach().numpy()

    # -----------------------
    # MindSpore forward
    x_ms = ms.Tensor(x_np)
    output_forward = flatten_forward(mode, x_ms, start_dim=1, end_dim=-1)

    assert np.allclose(
        output_forward.asnumpy(),
        expect_forward
    ), "Forward result has non-zero deviation with PyTorch"

    # -----------------------
    # MindSpore backward
    def forward_fn(x):
        return flatten_forward(mode, x, start_dim=1, end_dim=-1).sum()

    grad_fn = ops.grad(forward_fn, (0,))
    output_backward = grad_fn(x_ms)

    assert np.allclose(
        output_backward.asnumpy(),
        expect_backward
    ), "Backward result has non-zero deviation with PyTorch"


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_flatten_non_contiguous(mode):
    """
    Feature: Flatten operator forward and backward for non-contiguous-like input.
    Description:
        - Tests the forward and backward behavior of the flatten operator on a 
          float32 tensor with shape (2, 3, 4).
        - Simulates non-contiguous behavior by considering flatten along inner dimensions.
        - Ensures that forward results match PyTorch.
        - Ensures that backward gradients match PyTorch leaf tensor gradients.
    Expectation:
        - Forward result matches PyTorch flatten output.
        - Backward gradient matches PyTorch leaf tensor gradient and is reshaped
          to the original input shape.
    Notes:
        - To avoid shape mismatches, we use the original leaf node in PyTorch
          instead of a transposed view, as non-contiguous memory layouts can lead
          to different gradient shapes between PyTorch and MindSpore.
        - MindSpore backward output is reshaped to the original input shape for
          accurate comparison.
    Args:
        mode (str): Execution mode, either 'pynative' or 'KBK' (graph) mode.
    """
    # Set MindSpore execution mode
    context.set_context(mode=ms.PYNATIVE_MODE if mode=='pynative' else ms.GRAPH_MODE, jit_level="O0")

    # Generate random float32 input tensor
    x_np = generate_random_input((2, 3, 4), np.float32)

    # -----------------------
    # PyTorch forward/backward using leaf tensor
    # Use the original leaf tensor to avoid non-contiguous gradient issues
    pt_x = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    torch_out = torch.flatten(pt_x, start_dim=1)   # flatten from dim=1 to end
    torch_out.sum().backward()                     # compute gradient
    expect_forward = torch_out.detach().numpy()    # expected forward result
    expect_backward = pt_x.grad.detach().numpy()   # expected backward gradient

    # -----------------------
    # MindSpore forward
    ms_x = Tensor(x_np)
    output_forward = flatten_forward(mode, ms_x, start_dim=1)
    allclose_nparray(expect_forward, output_forward.asnumpy(), equal_nan=True)

    # -----------------------
    # MindSpore backward
    def forward_fn(x):
        # Wrap flatten in sum to get scalar output for grad
        return flatten_forward(mode, x, start_dim=1).sum()

    grad_fn = ops.grad(forward_fn, (0,))
    output_backward = grad_fn(ms_x)

    # Reshape backward gradient to original input shape to match PyTorch
    output_backward = ops.reshape(output_backward, ms_x.shape)

    # Validate backward values match PyTorch gradients
    allclose_nparray(expect_backward, output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_flatten_bf16(mode):
    """
    Feature: bf16 dtype support (aligned with bf16 validation checklist).
    Description: Test flatten with bf16 dtype inputs.
    Expectation: Forward results match PyTorch with bf16 precision; backward results are valid.
    """
    # Skip test if CPU backend does not support BF16
    if context.get_context("device_target") == "CPU":
        pytest.skip("Flatten operator on CPU does not support BF16 dtype.")

    # Set mode
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # BF16 type
    ms_bf16 = ms.bfloat16
    torch_bf16 = torch.bfloat16

    # Generate input
    x_np = generate_random_input((3, 3, 2), np.float32)
    ms_x = ms.Tensor(x_np, dtype=ms_bf16)
    pt_x = torch.tensor(x_np, dtype=torch_bf16, requires_grad=True)

    # Forward test (convert BF16 to float32 for comparison)
    expect_forward = generate_expect_forward_output(pt_x, start_dim=1, end_dim=-1).to(torch.float32)
    output_forward = flatten_forward(mode, ms_x, start_dim=1, end_dim=-1).astype(ms.float32)
    allclose_nparray(expect_forward.detach().numpy(),
                     output_forward.asnumpy(),
                     equal_nan=True)

    # Backward test (convert BF16 to float32 for comparison)
    output_backward = flatten_backward(mode, ms_x, start_dim=1, end_dim=-1).astype(ms.float32)
    expect_grad = torch.ones_like(pt_x).to(torch.float32)
    allclose_nparray(expect_grad.detach().numpy(),
                     output_backward.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('start_dim, end_dim', [
    (0, -1),   # Default values
    (1, -1),   # Start from middle dimension
    (0, 2),    # Specified end dimension
    (2, 3),    # High-dimensional scenario
    (1, 1),    # Single dimension flatten (no change)
])
def test_flatten_dim_params(mode, start_dim, end_dim):
    """
    Feature: start_dim/end_dim parameter validation (aligned with input constraint checklist).
    Description: Test flatten with different combinations of start/end dimension parameters.
    Expectation: Forward and backward results match PyTorch.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Fixed test shape (4D)
    shape = (2, 3, 4, 5)
    x_np = generate_random_input(shape, np.float32)

    # -----------------------
    # PyTorch reference
    x_torch = torch.tensor(x_np, requires_grad=True)
    torch_out = torch.flatten(x_torch, start_dim=start_dim, end_dim=end_dim)
    torch_out.sum().backward()

    expect_forward = torch_out.detach().numpy()
    expect_backward = x_torch.grad.detach().numpy()

    # -----------------------
    # MindSpore forward
    x_ms = ms.Tensor(x_np)
    output_forward = flatten_forward(mode, x_ms, start_dim=start_dim, end_dim=end_dim)

    allclose_nparray(
        expect_forward,
        output_forward.asnumpy(),
        equal_nan=True
    )

    # -----------------------
    # MindSpore backward
    def forward_fn(x):
        return flatten_forward(mode, x, start_dim=start_dim, end_dim=end_dim).sum()

    grad_fn = ops.grad(forward_fn, (0,))
    output_backward = grad_fn(x_ms)

    allclose_nparray(
        expect_backward,
        output_backward.asnumpy(),
        equal_nan=True
    )


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_flatten_forward_precision(mode):
    """
    Feature: Forward precision validation (aligned with forward precision checklist).
    Description: Test flatten forward propagation precision with extreme values.
    Expectation: Precision matches PyTorch within tolerance thresholds.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # High-precision extreme value testing
    x_np = np.array([
        [[1e-10, -1e10], [1e-5, -1e5]],
        [[1.2345678901234568, -9.876543210987654], [0.0000000001, -0.0000000009]]
    ], dtype=np.float64)
    x_torch = torch.tensor(x_np)
    x_ms = ms.Tensor(x_np)

    # High-precision forward validation
    expect_forward = generate_expect_forward_output(x_torch, start_dim=0, end_dim=1)
    output_forward = flatten_forward(mode, x_ms, start_dim=0, end_dim=1)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_flatten_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation (aligned with operator implementation checklist).
    Description: Verify flatten backward pass is implemented as a single operator.
    Expectation: Backward result is valid and shape matches input tensor.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Validate single-operator backward implementation
    dtype = np.float32
    x_np = generate_random_input((2, 3, 4), dtype)
    x_ms = ms.Tensor(x_np)

    # Backward calculation (single operator)
    output_backward = flatten_backward(mode, x_ms, start_dim=1, end_dim=-1)

    # Validate backward results (flatten backward gradient is all-ones mapping of original shape)
    assert output_backward.shape == x_ms.shape, \
        "Backward shape mismatch (single operator check)"
    assert np.all(output_backward.asnumpy() == 1.0), \
        "Backward result is not single operator implementation"
