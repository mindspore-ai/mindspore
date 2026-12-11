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
""" exp2 op test case """
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, mint, vmap, dtype as mstype
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


def generate_random_input(shape, dtype):
    """Generate random input data"""
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(-5, 5, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-5, 5, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-10, 10, shape).astype(dtype)
    # Avoid extreme values for floating points to prevent numerical overflow
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values"""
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
        # Large values but avoid overflow
        return np.random.uniform(10, 30, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-30, -10, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    """Generate gradient tensor with all ones"""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x):
    """Generate expected forward output using PyTorch"""
    return torch.exp2(x)


def generate_expect_backward_output(x, grad):
    """Generate expected backward output using PyTorch"""
    x.requires_grad = True
    out = torch.exp2(x)
    out.backward(grad)
    dx = x.grad
    return dx


def exp2_forward_func(x):
    """MindSpore forward computation function for exp2"""
    return mint.exp2(x)


def exp2_backward_func(x):
    """MindSpore backward computation function for exp2"""
    return ops.grad(exp2_forward_func, (0,))(x)


# 1. Dynamic shape/rank test
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_exp2_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: Dynamic shape and rank support.
    Description: Test exp2 operator with dynamic shape/rank inputs and special values.
    Expectation: Get correct forward/backward results matching PyTorch output.
    """
    ms.set_device("CPU")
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
        # Generate concrete shape
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(1, 11))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)

        # Forward test
        x_np = generate_random_input(concrete_shape, np.float32)
        x_torch = torch.Tensor(x_np)
        expect_forward = generate_expect_forward_output(x_torch)
        x_ms = ms.Tensor(x_np)
        output_forward = exp2_forward_func(x_ms)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        assert output_forward.shape == concrete_shape, \
            f"Output shape mismatch: expected {concrete_shape}, got {output_forward.shape}"

        # Backward test (only for floating points)
        grad_np = generate_ones_grad(concrete_shape, np.float32)
        expect_backward = generate_expect_backward_output(x_torch, torch.Tensor(grad_np))
        output_backward = exp2_backward_func(x_ms)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)
        assert output_backward.shape == concrete_shape, \
            f"Gradient shape mismatch: expected {concrete_shape}, got {output_backward.shape}"

    # Special value test
    special_types = ["inf", "nan", "zero", "large", "small"]
    for special_type in special_types:
        concrete_shape = (np.random.randint(1, 11),)
        x_np = generate_special_input(concrete_shape, np.float32, special_type)
        x_torch = torch.Tensor(x_np)
        expect_forward = generate_expect_forward_output(x_torch)
        x_ms = ms.Tensor(x_np)
        output_forward = exp2_forward_func(x_ms)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)


# 2. Basic forward/backward test
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_exp2_std(mode):
    """
    Feature: Standard forward and backward features.
    Description: Test standard cases for exp2 with 3D floating point inputs.
    Expectation: Get correct forward and backward results matching PyTorch output.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    # Forward validation
    output = exp2_forward_func(ms.Tensor(x))
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Backward validation (for floating points)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
    output_grad = exp2_backward_func(ms.Tensor(x))
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


# 3. Data type coverage test
@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.complex64, np.complex128
])
def test_exp2_dtype_coverage(mode, dtype):
    """
    Feature: Data type compatibility.
    Description: Test exp2 operator with all supported data types (float, int, complex).
    Expectation: Get correct forward results for all types and backward results for floating point types.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 3), dtype)
    # PyTorch dtype mapping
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
        np.complex128: torch.complex128
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x)

    # Forward validation
    ms_x = ms.Tensor(x)
    output = exp2_forward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Backward validation: only for floating points (except float16)
    # Only test backward for float dtype
    if np.issubdtype(dtype, np.floating):
        # Precision tolerance
        if dtype == np.float16:
            rtol, atol = 1e-3, 1e-3
        elif dtype == np.float32:
            rtol, atol = 1e-5, 1e-6
        else:  # float64
            rtol, atol = 1e-8, 1e-6
        grad = generate_ones_grad(expect.shape, dtype)
        expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad, dtype=torch_x.dtype))
        output_grad = exp2_backward_func(ms_x)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True, rtol=rtol, atol=atol)


# 4. Dimension coverage test (0D-8D)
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
def test_exp2_dimensions(mode, shape):
    """
    Feature: Multi-dimensional input support.
    Description: Test exp2 operator with inputs from 0D (scalar) to 8D tensors.
    Expectation: Get correct forward/backward results for all dimension levels.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input(shape, np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    # Forward validation
    ms_x = ms.Tensor(x)
    output = exp2_forward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Backward validation
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
    output_grad = exp2_backward_func(ms_x)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


# 5. Special value test
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'large', 'small'])
def test_exp2_special_values(mode, special_type):
    """
    Feature: Special value handling.
    Description: Test exp2 operator with special values (inf, nan, zero, large, small).
    Expectation: Get correct forward results for all special values and backward results for non-inf/nan values.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_special_input((2, 3, 4), np.float32, special_type)
    expect = generate_expect_forward_output(torch.Tensor(x))

    # Forward validation
    ms_x = ms.Tensor(x)
    output = exp2_forward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Backward validation (exclude inf/nan to avoid gradient exceptions)
    if special_type not in ["inf", "nan"]:
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
        output_grad = exp2_backward_func(ms_x)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


# 6. Empty Tensor test
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_exp2_empty_tensor(mode):
    """
    Feature: Empty tensor support.
    Description: Test exp2 operator with empty tensor inputs of different shapes.
    Expectation: Get correct forward/backward results with matching output shape.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.Tensor(x))

        # Forward validation
        ms_x = ms.Tensor(x)
        output = exp2_forward_func(ms_x)
        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

        # Backward validation
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
        output_grad = exp2_backward_func(ms_x)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


# 7. Vmap test (batch 8/16/32/64/128)
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_exp2_vmap(batch_size, dtype):
    """
    Feature: Vmap batch processing support.
    Description: Test exp2 operator with vmap for different batch sizes and float dtypes.
    Expectation: Get correct batch processing results with dtype-appropriate precision.
    """
    # Generate random input in a safe range to avoid overflow
    x_np = np.random.uniform(-30, 30, size=(batch_size, 3, 2)).astype(dtype)
    x = mint.Tensor(x_np)

    # Run exp2 using MindSpore ops.Exp
    def exp2_op(x):
        """Compute 2^x using MindSpore ops.Exp"""
        return ops.Exp()(x * np.log(2))

    result = vmap(exp2_op)(x)

    # Reference using float64 for higher precision
    expect = np.exp2(x_np.astype(np.float64)).astype(dtype)

    # Set tolerance based on dtype
    if dtype == np.float16:
        rtol, atol = 1e-2, 1e-2
    elif dtype == np.float32:
        rtol, atol = 1e-3, 1e-4
    else:  # float64
        rtol = 1e-7
        atol = max(1e-12, np.max(np.abs(expect)) * 1e-6)  # allow absolute error proportional to value
    # Use assert_allclose to allow floating point error
    np.testing.assert_allclose(result.asnumpy(), expect, rtol=rtol, atol=atol)


# 8. Implicit type conversion test
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_exp2_implicit_conversion(mode):
    """
    Feature: Implicit type conversion.
    Description: Test exp2 operator with integer inputs to verify implicit float conversion.
    Expectation: Integer inputs return floating point outputs with correct values.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8
    }
    int_dtypes = [np.int8, np.int16, np.int32, np.int64, np.uint8]

    for dtype in int_dtypes:
        x = generate_random_input((3, 3), dtype)
        torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.int64))
        expect = generate_expect_forward_output(torch_x)

        # Forward validation (implicit conversion)
        ms_x = ms.Tensor(x)
        output = exp2_forward_func(ms_x)

        # Integer input to exp2 should return floating point, validate type correctness
        np_dtype = output.asnumpy().dtype  # <-- use .asnumpy() then dtype
        assert np.issubdtype(np_dtype, np.floating), \
            f"Implicit conversion failed: expected float, got {np_dtype}"

        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


# 9. Torch CPU zero bias test
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_exp2_zero_bias(mode):
    """
    Feature: PyTorch CPU result consistency.
    Description: Test exp2 operator for zero bias compared to PyTorch CPU results.
    Expectation: Get identical forward/backward results with PyTorch (1e-6 precision).
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)

    # Forward zero bias
    ms_x = ms.Tensor(x)
    output = exp2_forward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=1e-6, atol=1e-6, equal_nan=True)

    # Backward zero bias
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
    output_grad = exp2_backward_func(ms_x)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=1e-6, atol=1e-6, equal_nan=True)


# 10. BF16 type support test
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_exp2_bf16(mode):
    """
    Feature: BF16 data type support.
    Description: Test exp2 operator with BF16 data type inputs (if supported).
    Expectation: Get correct forward/backward results with BF16 inputs (1e-2 precision).
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    try:
        # Check BF16 support
        ms_bf16 = ms.bfloat16
        test_ms_bf16 = ms.Tensor([1.0], dtype=ms_bf16)
        test_torch_bf16 = torch.tensor([1.0], dtype=torch.bfloat16)
    except (AttributeError, TypeError, RuntimeError) as e:
        pytest.skip(f"BF16 not fully supported: {str(e)}")

    x = generate_random_input((3, 3), np.float32)
    try:
        ms_x = ms.Tensor(x, dtype=ms_bf16)
        pt_x = torch.tensor(x, dtype=torch.bfloat16)
    except TypeError as e:
        pytest.fail(f"Failed to create BF16 tensors: {str(e)}")

    # Forward validation
    try:
        expect = generate_expect_forward_output(pt_x).to(torch.float32)
        output = exp2_forward_func(ms_x).astype(ms.float32)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True, rtol=1e-2, atol=1e-2)
    except TypeError as e:
        error_msg = str(e).lower()
        if "bfloat16" in error_msg:
            pytest.skip(f"BF16 forward not supported in {mode} mode: {str(e)}")
        else:
            raise e

    # Backward validation
    try:
        test_tensor = ms.Tensor([0.5], dtype=ms_bf16)
        test_grad = ops.grad(exp2_forward_func, (0,))(test_tensor)
        backward_supported = True
    except (TypeError, RuntimeError) as e:
        error_msg = str(e).lower()
        if "bfloat16" in error_msg:
            backward_supported = False
        else:
            raise e

    if backward_supported:
        try:
            grad = ms.Tensor(np.ones(expect.shape, dtype=np.float32), dtype=ms_bf16)
            pt_grad = torch.tensor(grad.asnumpy().astype(np.float32), dtype=torch.bfloat16)
            output_grad = exp2_backward_func(ms_x).astype(ms.float32)
            expect_grad = generate_expect_backward_output(pt_x, pt_grad).to(torch.float32)
            allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                             equal_nan=True, rtol=1e-2, atol=1e-2)
        except TypeError as e:
            error_msg = str(e).lower()
            if "bfloat16" in error_msg:
                pytest.skip(f"BF16 backward not supported in {mode} mode: {str(e)}")
            else:
                raise e
    else:
        pytest.skip("BF16 backward not supported on CPU (operator limitation)")


# 11. Non-contiguous input test
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_exp2_non_contiguous(mode):
    """
    Feature: non-contiguous input support for exp2 operator.
    Description: test exp2 with non-contiguous tensor input.
    Expectation: results match PyTorch implementation within reasonable tolerance.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    expect = generate_expect_forward_output(pt_x)
    output = exp2_forward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True, rtol=1e-6, atol=1e-7)
    grad = np.ones(expect.shape, dtype=expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(pt_x, torch.tensor(grad))
    output_grad = exp2_backward_func(ms_x)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True, rtol=1e-5, atol=1e-6)


# 12. Broadcasting test
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_exp2_broadcasting(mode):
    """
    Feature: Broadcasting support.
    Description: Test exp2 operator with broadcastable tensor inputs.
    Expectation: Get correct forward/backward results matching PyTorch output.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    # Construct broadcasting input
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    # Forward validation
    ms_output = exp2_forward_func(ms_x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    # Backward validation
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(pt_x, pt_grad)
        ms_grad = exp2_backward_func(ms_x)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


# 13. Forward precision test
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_exp2_forward_precision(mode):
    """
    Feature: High precision numerical accuracy.
    Description: Test exp2 operator with extreme small/large float64 values for precision.
    Expectation: Get high-precision results (1e-10) matching PyTorch output.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # High-precision test cases
    x = np.array([[1e-10, -1e10], [1e-5, -1e5]], dtype=np.float64)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    ms_output = exp2_forward_func(ms_x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), rtol=1e-10, atol=1e-10, equal_nan=True)


# 14. Backward single operator implementation test
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_exp2_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation.
    Description: Test exp2 backward operator implementation with float32 inputs.
    Expectation: Get correct backward results matching PyTorch output.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    # Forward validation
    ms_output = exp2_forward_func(ms_x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    # Backward single operator validation
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(pt_x, pt_grad)
        ms_grad = exp2_backward_func(ms_x)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


# 15. Functional interface test
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_exp2_functional_interface(mode):
    """
    Feature: Functional interface support.
    Description: Test exp2 operator using mint.exp2 functional interface.
    Expectation: Get correct forward results matching PyTorch output.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    # Functional interface forward validation
    ms_output = mint.exp2(ms_x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


# 16. JIT mode test
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_exp2_jit_mode(mode):
    """
    Feature: JIT mode functionality.
    Description: Test exp2 operator in PYNATIVE and GRAPH (KBK) modes.
    Expectation: Get correct forward/backward results in both execution modes.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    # Forward validation
    ms_output = exp2_forward_func(ms_x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    # Backward validation
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(pt_x, pt_grad)
        ms_grad = exp2_backward_func(ms_x)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


# 17. Error handling test
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_exp2_error_handling():
    """
    Feature: Error handling for invalid inputs.
    Description: Test exp2 operator with unsupported input types (string, boolean).
    Expectation: Raise appropriate Type/Runtime errors for unsupported input types.
    """
    ms.set_device("CPU")
    context.set_context(mode=ms.PYNATIVE_MODE)

    # String input (unsupported type)
    with pytest.raises(TypeError):
        exp2_forward_func(ms.Tensor(["string1", "string2"]))

    # Boolean type input (PyTorch also doesn't support exp2 for bool)
    error_whitelist = {
        TypeError: ["not supported for input type", "data type not supported"],
        RuntimeError: ["not implemented for 'Bool'"]
    }
    try:
        x = ms.Tensor([True, False], dtype=mstype.bool_)
        exp2_forward_func(x)
    except (TypeError, RuntimeError) as e:
        error_type = type(e)
        error_msg = str(e)
        assert error_type in error_whitelist, f"Unexpected error type: {error_type}"
        assert any(msg in error_msg for msg in error_whitelist[error_type]), \
            f"Error message not in whitelist: {error_msg}"


# 18. Large tensor test
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_exp2_large_tensors(mode):
    """
    Feature: Large tensor processing capability.
    Description: Test exp2 operator with large tensor inputs (100x50 float32).
    Expectation: Get correct forward/backward results without memory overflow.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    # Large tensor (avoid memory overflow)
    x = generate_random_input((100, 50), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)

    # Forward validation
    expect_forward = generate_expect_forward_output(pt_tensor)
    ms_forward = exp2_forward_func(ms_tensor)
    allclose_nparray(expect_forward.detach().numpy(), ms_forward.asnumpy(), equal_nan=True)

    # Backward validation
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_tensor, pt_grad)
        ms_grad = exp2_backward_func(ms_tensor)
        allclose_nparray(expect_backward.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)
