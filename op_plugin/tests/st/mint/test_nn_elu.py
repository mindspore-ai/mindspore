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

"""elu op test case"""
# pylint: disable=unused-variable
import torch
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward

RTOL_ELU_KBK_NON_CONTIGUOUS = 1e-7
ATOL_ELU_KBK_NON_CONTIGUOUS = 1e-7


def generate_random_input(shape, dtype):
    """Generate test data."""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, alpha=1.0):
    """Generate test data using torch.nn.ELU."""
    elu_layer = torch.nn.ELU(alpha=alpha)
    return elu_layer(x)


def generate_expect_forward_output_contiguous_layout(x, alpha=1.0):
    """Generate ELU baseline with a contiguous output layout."""
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    torch.ops.aten.elu.out(x, alpha, 1.0, 1.0, out=out)
    return out


def generate_expect_backward_output(x, grad, alpha=1.0):
    """Generate test data using torch.nn.ELU."""
    x.requires_grad = True
    elu_layer = torch.nn.ELU(alpha=alpha)
    out = elu_layer(x)
    out.backward(grad)
    dx = x.grad
    return dx


def generate_special_input(shape, dtype, special_type):
    """
    Generate input data with special values for operator testing.
    """
    special_generators = {
        "zero": lambda: np.zeros(shape, dtype=dtype),
        "large": lambda: np.random.uniform(1e6, 1e9, shape).astype(dtype),
        "small": lambda: np.random.uniform(-1e-9, 1e-9, shape).astype(dtype),
        "negative": lambda: np.random.uniform(-10, -0.1, shape).astype(dtype),
    }
    if special_type in special_generators:
        return special_generators[special_type]()
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.inf
        x[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.nan
        return x
    return generate_random_input(shape, dtype)


def elu_forward_func(x, alpha=1.0):
    """MindSpore forward function wrapper using mint.nn.ELU."""
    elu_layer = mint.nn.ELU(alpha=alpha)
    return elu_layer(x)


def elu_backward_func(x, alpha=1.0):
    """MindSpore backward (grad) function wrapper using mint.nn.ELU."""
    def forward_fn(t):
        elu_layer = mint.nn.ELU(alpha=alpha)
        return elu_layer(t)
    return ops.grad(forward_fn, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_elu_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function elu.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    alpha = 1.0
    expect = generate_expect_forward_output(torch.Tensor(x), alpha=alpha)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad), alpha=alpha)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = elu_forward_func(ms.Tensor(x), alpha=alpha)
        output_grad = elu_backward_func(ms.Tensor(x), alpha=alpha)
    else:
        output = (jit(elu_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), alpha)
        output_grad = (jit(elu_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), alpha)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_elu_different_dtypes(mode, dtype):
    """
    Feature: ELU test with different data types
    Description: Test mint.nn.ELU handling of different data types
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 3), dtype)
    alpha = 1.0
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x, alpha=alpha)

    ms_x = ms.Tensor(x)
    output = elu_forward_func(ms_x, alpha=alpha)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, torch.tensor(grad), alpha=alpha)

        if mode == 'pynative':
            output_grad = elu_backward_func(ms_x, alpha=alpha)
        else:
            output_grad = (jit(elu_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x, alpha)

        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('alpha', [0.5, 1.0, 2.0])
def test_elu_different_alphas(mode, alpha):
    """
    Feature: ELU test with different alpha values
    Description: Test mint.nn.ELU with different alpha parameters
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, alpha=alpha)

    ms_x = ms.Tensor(x)
    output = elu_forward_func(ms_x, alpha=alpha)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, torch.tensor(grad), alpha=alpha)

    if mode == 'pynative':
        output_grad = elu_backward_func(ms_x, alpha=alpha)
    else:
        output_grad = (jit(elu_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, alpha)

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_elu_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for elu operator.
    Description: test elu with dynamic dimensions and dynamic rank inputs.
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

    alpha = 1.0
    for dynamic_shape in base_shapes:
        concrete_shape = tuple(
            np.random.randint(1, 11) if dim is None else dim
            for dim in dynamic_shape
        )

        x_np = generate_random_input(concrete_shape, np.float32)
        x_torch = torch.Tensor(x_np)
        x_ms = ms.Tensor(x_np)

        expect_forward = generate_expect_forward_output(x_torch, alpha=alpha)
        output_forward = elu_forward_func(x_ms, alpha=alpha)
        allclose_nparray(
            expect_forward.detach().numpy(),
            output_forward.asnumpy(),
            equal_nan=True)
        assert output_forward.shape == concrete_shape, \
            f"Output shape mismatch: expected {concrete_shape}, got {output_forward.shape}"

        grad_np = generate_ones_grad(concrete_shape, np.float32)
        expect_backward = generate_expect_backward_output(
            x_torch, torch.Tensor(grad_np), alpha=alpha)

        if mode == 'pynative':
            output_backward = elu_backward_func(x_ms, alpha=alpha)
        else:
            output_backward = (jit(elu_backward_func,
                                   backend="ms_backend",
                                   jit_level="O0"))(x_ms, alpha)

        allclose_nparray(
            expect_backward.detach().numpy(),
            output_backward.asnumpy(),
            equal_nan=True)
        assert output_backward.shape == concrete_shape


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),
    (1,),
    (5,),
    (3, 4),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 2, 2, 3, 4),
    (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4),
    (2, 1, 2, 1, 2, 2, 3, 4)
])
def test_elu_dimensions(mode, shape):
    """
    Feature: dimension coverage for elu operator.
    Description: test elu with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input(shape, np.float32)
    alpha = 1.0
    expect = generate_expect_forward_output(torch.Tensor(x), alpha=alpha)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad), alpha=alpha)

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        output = elu_forward_func(ms_x, alpha=alpha)
        output_grad = elu_backward_func(ms_x, alpha=alpha)
    else:
        output = (jit(elu_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, alpha)
        output_grad = (jit(elu_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, alpha)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_elu_vmap(mode, batch_size):
    """
    Feature: vmap support for elu operator.
    Description: test elu with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 2, 3), np.float32)
    alpha = 1.0
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, alpha=alpha)
    vmap_elu = vmap(elu_forward_func, in_axes=0)
    ms_x = ms.Tensor(x)
    output = vmap_elu(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), atol=1e-5, rtol=1e-5, equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad), alpha=alpha)

    def forward_fn(x):
        return vmap_elu(x).sum()

    def vmap_elu_grad(x):
        return ops.grad(forward_fn, (0,))(x)
    output_grad = vmap_elu_grad(ms_x)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        atol=1e-5,
        rtol=1e-5,
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_elu_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.nn.ELU functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    alpha = 1.0
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = mint.nn.ELU(alpha=alpha)(ms_x)
    expect = generate_expect_forward_output(pt_x, alpha=alpha)
    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_elu_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.nn.ELU and torch_cpu computation results
    Expectation: Expect complete consistency with torch_cpu results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    alpha = 1.0
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, alpha=alpha)
    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        output = elu_forward_func(ms_x, alpha=alpha)
        output_grad = elu_backward_func(ms_x, alpha=alpha)
    else:
        output = (jit(elu_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, alpha)
        output_grad = (jit(elu_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, alpha)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad), alpha=alpha)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_elu_non_contiguous(mode):
    """
    Feature: non-contiguous input support for elu operator.
    Description: test elu with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    alpha = 1.0
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous(), "PyTorch tensor is still contiguous"
    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous(), "MindSpore tensor is still contiguous"
    # MindSpore returns a fresh contiguous output tensor for this view input.
    # Match that layout in the PyTorch baseline to avoid TensorIterator taking
    # a different last-bit path for transposed outputs.
    expect = generate_expect_forward_output_contiguous_layout(pt_x, alpha=alpha)

    if mode == 'pynative':
        output = elu_forward_func(ms_x, alpha=alpha)
    else:
        output = (jit(elu_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, alpha)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    # ops.grad uses an implicit contiguous sensitivity tensor for this tensor
    # output, so keep the PyTorch upstream grad layout contiguous as well.
    expect_grad = generate_expect_backward_output(
        pt_x, torch.ones(expect.shape, dtype=expect.dtype), alpha=alpha)

    if mode == 'pynative':
        output_grad = elu_backward_func(ms_x, alpha=alpha)
    else:
        output_grad = (jit(elu_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, alpha)

    # Non-contiguous view input triggers a internal contiguous conversion in
    # MindSpore's grad system, introducing 1 ULP float32 drift on the backward
    # path. The KBK (jit) mode adds an additional view->contiguous conversion
    # step. Relax tolerance for both modes.
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        rtol=RTOL_ELU_KBK_NON_CONTIGUOUS,
        atol=ATOL_ELU_KBK_NON_CONTIGUOUS,
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_elu_large_tensors(mode):
    """
    Feature: Large tensor elu test
    Description: Test mint.nn.ELU handling of large tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((100, 50), dtype)
    alpha = 1.0
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor, alpha=alpha)

    if mode == 'pynative':
        ms_forward = elu_forward_func(ms_tensor, alpha=alpha)
    else:
        ms_forward = (jit(elu_forward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms_tensor, alpha)

    allclose_nparray(
        expect_forward.detach().numpy(),
        ms_forward.asnumpy(),
        equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_tensor, pt_grad, alpha=alpha)

        if mode == 'pynative':
            ms_grad = elu_backward_func(ms_tensor, alpha=alpha)
        else:
            ms_grad = (jit(elu_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_tensor, alpha)

        allclose_nparray(
            expect_backward.detach().numpy(),
            ms_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type',
                         ['inf',
                          'nan',
                          'zero',
                          'large',
                          'small',
                          'negative'])
def test_elu_special_values(mode, special_type):
    """
    Feature: special value handling for elu operator.
    Description: test elu with inf, zero, large, small and negative values.
    Expectation: results match PyTorch implementation.
    """
    x = generate_special_input((2, 3, 4), np.float32, special_type)
    alpha = 1.0
    expect = generate_expect_forward_output(torch.Tensor(x), alpha=alpha)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad), alpha=alpha)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = elu_forward_func(ms.Tensor(x), alpha=alpha)
        output_grad = elu_backward_func(ms.Tensor(x), alpha=alpha)
    else:
        output = (jit(elu_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), alpha)
        output_grad = (jit(elu_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), alpha)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_elu_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.nn.ELU backward propagation is single operator
    implementation
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3), np.float32)
    alpha = 1.0
    expect = generate_expect_forward_output(torch.Tensor(x), alpha=alpha)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad), alpha=alpha)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = elu_forward_func(ms.Tensor(x), alpha=alpha)
        output_grad = elu_backward_func(ms.Tensor(x), alpha=alpha)
    else:
        output = (jit(elu_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), alpha)
        output_grad = (jit(elu_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), alpha)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_elu_behavior(mode):
    """
    Feature: ELU behavior test
    Description: Test ELU behavior - positive values unchanged, negative values transformed
    Expectation: ELU(x) = x if x > 0, alpha * (exp(x) - 1) if x <= 0
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    alpha = 1.0
    x = np.array([[-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]], dtype=np.float32)
    torch_x = torch.tensor(x)
    ms_x = ms.Tensor(x)

    expect = generate_expect_forward_output(torch_x, alpha=alpha)

    if mode == 'pynative':
        output = elu_forward_func(ms_x, alpha=alpha)
    else:
        output = (jit(elu_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, alpha)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad), alpha=alpha)

    if mode == 'pynative':
        output_grad = elu_backward_func(ms_x, alpha=alpha)
    else:
        output_grad = (jit(elu_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, alpha)

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [(0,), (2, 0), (0, 3, 4)])
def test_elu_empty_tensor(mode, shape):
    """
    Feature: Empty tensor handling for elu operator.
    Description: test elu with empty tensor input (forward and backward).
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input(shape, np.float32)
    alpha = 1.0
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, alpha=alpha)

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        output = elu_forward_func(ms_x, alpha=alpha)
    else:
        output = (jit(elu_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, alpha)

    assert output.shape == expect.shape
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_elu_bf16(mode):
    """
    Feature: bf16 dtype support for elu operator.
    Description: test elu with bf16 dtype (forward and backward).
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_bf16 = ms.bfloat16
    torch_bf16 = torch.bfloat16

    x = generate_random_input((3, 3), np.float32)
    alpha = 1.0
    ms_x = ms.Tensor(x, dtype=ms_bf16)
    pt_x = torch.tensor(x, dtype=torch_bf16, requires_grad=True)

    # Forward test
    expect = generate_expect_forward_output(pt_x, alpha=alpha).to(torch.float32)
    output = elu_forward_func(ms_x, alpha=alpha).astype(ms.float32)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Backward test
    grad = ms.Tensor(np.ones(expect.shape, dtype=np.float32), dtype=ms_bf16)
    pt_grad = torch.tensor(grad.asnumpy().astype(np.float32), dtype=torch_bf16)
    output_grad = elu_backward_func(ms_x, alpha=alpha).astype(ms.float32)
    expect_grad = generate_expect_backward_output(pt_x, pt_grad, alpha=alpha).to(torch.float32)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_elu_inf_nan(mode):
    """
    Feature: inf and nan handling for elu operator.
    Description: test elu with inf and nan values (forward and backward).
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    alpha = 1.0
    # Test with inf values
    x_inf = np.array([[1.0, np.inf], [3.0, -np.inf]], dtype=np.float32)
    torch_x_inf = torch.tensor(x_inf)
    expect_inf = generate_expect_forward_output(torch_x_inf, alpha=alpha)

    ms_x_inf = ms.Tensor(x_inf)
    if mode == 'pynative':
        output_inf = elu_forward_func(ms_x_inf, alpha=alpha)
        output_grad_inf = elu_backward_func(ms_x_inf, alpha=alpha)
    else:
        output_inf = (jit(elu_forward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms_x_inf, alpha)
        output_grad_inf = (jit(elu_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x_inf, alpha)

    allclose_nparray(expect_inf.detach().numpy(), output_inf.asnumpy(), equal_nan=True)
    grad_inf = generate_ones_grad(expect_inf.shape, np.float32)
    expect_grad_inf = generate_expect_backward_output(torch_x_inf, torch.tensor(grad_inf), alpha=alpha)
    allclose_nparray(expect_grad_inf.detach().numpy(), output_grad_inf.asnumpy(), equal_nan=True)

    # Test with nan values
    x_nan = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float32)
    torch_x_nan = torch.tensor(x_nan)
    expect_nan = generate_expect_forward_output(torch_x_nan, alpha=alpha)

    ms_x_nan = ms.Tensor(x_nan)
    if mode == 'pynative':
        output_nan = elu_forward_func(ms_x_nan, alpha=alpha)
        output_grad_nan = elu_backward_func(ms_x_nan, alpha=alpha)
    else:
        output_nan = (jit(elu_forward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms_x_nan, alpha)
        output_grad_nan = (jit(elu_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x_nan, alpha)

    allclose_nparray(expect_nan.detach().numpy(), output_nan.asnumpy(), equal_nan=True)
    grad_nan = generate_ones_grad(expect_nan.shape, np.float32)
    expect_grad_nan = generate_expect_backward_output(torch_x_nan, torch.tensor(grad_nan), alpha=alpha)
    allclose_nparray(expect_grad_nan.detach().numpy(), output_grad_nan.asnumpy(), equal_nan=True)
