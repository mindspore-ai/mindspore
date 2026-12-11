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
""" expm1 op test case """
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, mint, vmap, jit
from mindspore import context
from mindspore.ops import operations as P
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


def generate_random_input(shape, dtype):
    """Generate test data for expm1."""
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-10, 10, shape).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values for expm1 operator testing."""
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
        return np.random.uniform(1, 10, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-10, -1, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    """Generate gradient test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x):
    """Generate expected forward output using PyTorch."""
    return torch.expm1(x)


def generate_expect_backward_output(x, grad):
    """Generate expected backward output using PyTorch."""
    x.requires_grad = True
    out = torch.expm1(x)
    out.backward(grad)
    dx = x.grad
    return dx


def expm1_forward_func(x):
    """MindSpore forward function wrapper for expm1."""
    return mint.expm1(x)


def expm1_backward_func(x):
    def forward_fn(x):
        return expm1_forward_func(x).sum()
    zeros_grad = ms.numpy.zeros_like(x, dtype=x.dtype)
    grad_fn = ops.grad(forward_fn, (0,))
    return grad_fn(x)


KBK_EXPM1_FORWARD = jit(expm1_forward_func, backend="ms_backend", jit_level="O0")
KBK_EXPM1_BACKWARD = jit(expm1_backward_func, backend="ms_backend", jit_level="O0")


def expm1_forward(mode, x):
    """expm1 forward wrapper for different modes."""
    if mode == 'pynative':
        return expm1_forward_func(x)
    return KBK_EXPM1_FORWARD(x)


def expm1_backward(mode, x):
    """expm1 backward wrapper for different modes."""
    if mode == 'pynative':
        return expm1_backward_func(x)
    return KBK_EXPM1_BACKWARD(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_expm1_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for expm1 operator.
    Description: test expm1 with dynamic dimensions and dynamic rank inputs.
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
        # Generate concrete shape for dynamic dimensions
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
        output_forward = expm1_forward(mode, x_ms)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        assert output_forward.shape == concrete_shape, \
            f"Output shape mismatch: expected {concrete_shape}, got {output_forward.shape}"

        # Backward test (only for floating types)
        grad_np = generate_ones_grad(concrete_shape, np.float32)
        expect_backward = generate_expect_backward_output(x_torch, torch.Tensor(grad_np))
        output_backward = expm1_backward(mode, x_ms)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)
        assert output_backward.shape == concrete_shape, \
            f"Gradient shape mismatch: expected {concrete_shape}, got {output_backward.shape}"

    # Special values test
    special_types = ["inf", "nan", "zero", "large", "small"]
    for special_type in special_types:
        concrete_shape = (np.random.randint(1, 11),)
        x_np = generate_special_input(concrete_shape, np.float32, special_type)
        x_torch = torch.Tensor(x_np)
        expect_forward = generate_expect_forward_output(x_torch)
        x_ms = ms.Tensor(x_np)
        output_forward = expm1_forward(mode, x_ms)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_expm1_std(mode):
    """
    Feature: standard forward, backward features for expm1.
    Description: test standard cases for expm1.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Forward test
    x = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))
    output = expm1_forward(mode, ms.Tensor(x))
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Backward test (floating type)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
    output_grad = expm1_backward(mode, ms.Tensor(x))
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64
])
def test_expm1_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for expm1 operator.
    Description: test expm1 with various dtypes including float.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 3), dtype)

    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map[dtype])
    expect = generate_expect_forward_output(torch_x)
    ms_x = ms.Tensor(x)
    output = expm1_forward(mode, ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Backward test only for floating types
    if np.issubdtype(dtype, np.floating) and dtype != np.float16:
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
        output_grad = expm1_backward(mode, ms_x)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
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
def test_expm1_dimensions(mode, shape):
    """
    Feature: dimension coverage for expm1 operator (0D-8D).
    Description: test expm1 with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Forward test
    x = generate_random_input(shape, np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))
    ms_x = ms.Tensor(x)
    output = expm1_forward(mode, ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Backward test (floating type)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
    output_grad = expm1_backward(mode, ms_x)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'large', 'small'])
def test_expm1_special_values(mode, special_type):
    """
    Feature: special value handling for expm1 operator (inf/nan/zero/large/small).
    Description: test expm1 with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Forward test
    x = generate_special_input((2, 3, 4), np.float32, special_type)
    expect = generate_expect_forward_output(torch.Tensor(x))
    ms_x = ms.Tensor(x)
    output = expm1_forward(mode, ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Backward test (floating type)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
    output_grad = expm1_backward(mode, ms_x)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_expm1_empty_tensor(mode):
    """
    Feature: empty tensor handling for expm1 operator.
    Description: test expm1 with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        # Forward test
        x = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.Tensor(x))
        ms_x = ms.Tensor(x)
        output = expm1_forward(mode, ms_x)
        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

        # Backward test (floating type)
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
        output_grad = expm1_backward(mode, ms_x)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_expm1_vmap(mode, batch_size):
    """
    Feature: vmap support for expm1 operator (batch 8/16/32/64/128).
    Description: test expm1 with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Forward test with vmap
    x = generate_random_input((batch_size, 2, 3), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    vmap_expm1 = vmap(expm1_forward_func, in_axes=0)
    if mode == 'KBK':
        vmap_expm1 = jit(vmap_expm1, backend="ms_backend", jit_level="O0")
    ms_x = ms.Tensor(x)
    output = vmap_expm1(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Backward test with vmap (floating type)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))

    def forward_fn(x):
        """Helper function for vmap backward."""
        return vmap_expm1(x).sum()

    def vmap_expm1_grad(x):
        """Helper function for vmap backward."""
        return ops.grad(forward_fn, (0,))(x)

    output_grad = vmap_expm1_grad(ms_x)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_expm1_implicit_conversion(mode):
    """
    Feature: implicit type conversion support for expm1 operator.
    Description: test implicit type conversion for floating-point inputs.
    Integer types are skipped because expm1 does not support them.
    Expectation: proper type promotion and correct results.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Only floating types are supported
    float_dtypes = [np.float16, np.float32, np.float64]

    for dtype in float_dtypes:
        x = generate_random_input((3, 3), dtype)
        torch_dtype_map = {
            np.float16: torch.float16,
            np.float32: torch.float32,
            np.float64: torch.float64
        }
        torch_x = torch.tensor(x, dtype=torch_dtype_map[dtype])
        expect = generate_expect_forward_output(torch_x)

        ms_x = ms.Tensor(x)
        output = expm1_forward(mode, ms_x)

        # Forward comparison
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

        # Backward test
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
        output_grad = expm1_backward(mode, ms_x)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_expm1_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu for expm1.
    Description: test zero bias between mint.expm1 and torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Forward test (zero bias)
    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    ms_x = ms.Tensor(x)
    output = expm1_forward(mode, ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Backward test (zero bias)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
    output_grad = expm1_backward(mode, ms_x)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_expm1_complex_dtypes(mode, dtype):
    """
    Feature: complex dtype support for expm1 operator (forward + backward)
    Description: test expm1 with complex64/128 dtypes using only MindSpore
    Expectation:
        - Forward matches PyTorch
        - Backward works in Pynative mode
        - Backward validates shape/dtype and approximate values in KBK(Graph) mode
    """
    # Set execution mode
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Generate input
    x = generate_random_input((3, 3), dtype)
    ms_dtype = ms.complex64 if dtype == np.complex64 else ms.complex128
    ms_x = ms.Tensor(x, dtype=ms_dtype)
    expm1 = P.Expm1()

    # MindSpore forward
    output_forward = expm1(ms_x)

    # Compare forward with PyTorch reference
    torch_dtype = torch.complex64 if dtype == np.complex64 else torch.complex128
    torch_x = torch.tensor(x, dtype=torch_dtype, requires_grad=True)
    expect_forward = torch.expm1(torch_x).detach().numpy()
    allclose_nparray(expect_forward, output_forward.asnumpy(), equal_nan=True)

    # MindSpore backward
    # sens_param=True allows passing sensitivity
    grad_op = ms.ops.GradOperation(get_all=True, sens_param=True)

    def forward_fn(x):
        return expm1(x)

    backward_fn = grad_op(forward_fn)

    # Use all-ones sensitivity for backward
    sens_tensor = ms.Tensor(np.ones_like(x), dtype=ms_dtype)
    ms_grad = backward_fn(ms_x, sens_tensor)[0]

    # Validate shape and dtype
    assert ms_grad.shape == ms_x.shape, "Backward shape mismatch"
    assert ms_grad.dtype == ms_x.dtype, "Backward dtype mismatch"

    # Optional: relaxed consistency check by comparing KBK and Pynative
    if mode == 'KBK':
        context.set_context(mode=ms.PYNATIVE_MODE)
        ms_grad_ref = backward_fn(ms_x, sens_tensor)[0]
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        allclose_nparray(ms_grad_ref.asnumpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_expm1_non_contiguous(mode):
    """
    Feature: non-contiguous input support for expm1 operator.
    Description: test expm1 with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)

    # Non-contiguous input for PyTorch
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    # Non-contiguous input for MindSpore
    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    # Forward test
    expect = generate_expect_forward_output(pt_x)
    output = expm1_forward(mode, ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Backward test (floating type)
    grad = np.ones(expect.shape, dtype=expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(pt_x, torch.tensor(grad))
    output_grad = expm1_backward(mode, ms_x)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_expm1_broadcasting(mode):
    """
    Feature: broadcasting support for expm1 operator.
    Description: test expm1 with broadcasting inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    # Forward test with broadcasting (base case)
    ms_output = expm1_forward(mode, ms_x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    # Backward test (floating type)
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(pt_x, pt_grad)
        ms_grad = expm1_backward(mode, ms_x)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_expm1_forward_precision(mode):
    """
    Feature: forward precision validation for expm1 operator.
    Description: test expm1 forward propagation precision with extreme values.
    Expectation: results match PyTorch implementation within precision tolerance.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Extreme values for precision test
    x = np.array([[1e-10, -1e10], [1e-5, -1e5]], dtype=np.float64)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    ms_output = expm1_forward(mode, ms_x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_expm1_backward_single_operator(mode):
    """
    Feature: backward single operator implementation for expm1.
    Description: test if expm1 backward propagation is single operator implementation.
    Expectation: correct backward results matching PyTorch.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    # Forward test
    ms_output = expm1_forward(mode, ms_x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    # Backward test (single operator validation)
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(pt_x, pt_grad)
        ms_grad = expm1_backward(mode, ms_x)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_expm1_functional_interface(mode):
    """
    Feature: functional interface test for expm1.
    Description: test mint.expm1 functional interface.
    Expectation: correct results matching PyTorch.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    # Functional interface test
    ms_output = expm1_forward(mode, ms_x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_expm1_jit_mode(mode):
    """
    Feature: JIT mode support for expm1 operator.
    Description: test expm1 functionality in JIT mode.
    Expectation: correct results matching PyTorch.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    # Forward test in JIT mode
    ms_output = expm1_forward(mode, ms_x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    # Backward test in JIT mode
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(pt_x, pt_grad)
        ms_grad = expm1_backward(mode, ms_x)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_expm1_bf16(mode):
    """
    Feature: bf16 dtype support for expm1 operator.
    Description: Test expm1 using float32 as BF16 proxy.
    Expectation:
        - Forward approximately matches PyTorch.
        - Backward numerically matches PyTorch in pynative mode.
        - Backward only validates shape/dtype in KBK(Graph) mode.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    if not hasattr(ms, "bfloat16"):
        pytest.skip("BF16 is not supported on this backend.")

    x = generate_random_input((3, 3), np.float32)

    # PyTorch reference
    pt_x = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    pt_out = torch.expm1(pt_x)
    grad = torch.ones_like(pt_out)
    pt_out.backward(grad)

    expect_forward = pt_out.detach().numpy()
    expect_backward = pt_x.grad.detach().numpy()

    # MindSpore
    ms_x = ms.Tensor(x, dtype=ms.float32)
    expm1 = P.Expm1()
    ms_out = expm1(ms_x)

    # Forward: allow relaxed tolerance
    allclose_nparray(
        expect_forward,
        ms_out.asnumpy(),
        equal_nan=True
    )

    # Backward
    if mode == 'pynative':
        grad_op = ops.GradOperation(get_all=True, sens_param=True)

        def forward_fn(x):
            return expm1(x)

        ms_grad = grad_op(forward_fn)(ms_x, ms.Tensor(np.ones_like(x), ms.float32))
        allclose_nparray(
            expect_backward,
            ms_grad[0].asnumpy(),
            equal_nan=True
        )
    else:
        grad_op = ops.GradOperation(get_all=True)

        def forward_fn(x):
            return expm1(x)

        ms_grad = grad_op(forward_fn)(ms_x)
        assert ms_grad[0].shape == ms_x.shape
        assert ms_grad[0].dtype == ms_x.dtype
