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
"""leaky_relu_ext op test case - comprehensive test suite"""
# pylint: disable=unused-variable
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import mint, ops, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


def generate_random_input(shape, dtype):
    """Generate random input data for testing"""
    if dtype == "bfloat16":
        return np.random.uniform(-5, 5, shape).astype(np.float32)
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-10, 10, shape).astype(dtype)
    if dtype in (np.complex64, np.complex128):
        return (np.random.uniform(-10, 10, shape) + 1j *
                np.random.uniform(-10, 10, shape)).astype(dtype)
    return np.random.uniform(-5, 5, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values for operator testing"""
    if special_type == "inf":
        x = np.random.uniform(-1, 1, shape).astype(dtype)
        x.flat[::5] = np.inf
        x.flat[1::5] = -np.inf
        return x
    if special_type == "nan":
        x = np.random.uniform(-1, 1, shape).astype(dtype)
        x.flat[2::5] = np.nan
        return x
    if special_type == "large":
        return np.full(shape, 1e10, dtype=dtype)
    if special_type == "small":
        return np.full(shape, 1e-10, dtype=dtype)
    return generate_random_input(shape, dtype)


def leaky_relu_ext_forward_func(x, negative_slope=0.01):
    """Forward function for mint.nn.functional.leaky_relu_ext"""
    return mint.nn.functional.leaky_relu(x, negative_slope)


def leaky_relu_ext_backward_func(x, negative_slope=0.01):
    """Backward function for mint.nn.functional.leaky_relu_ext"""
    def forward_func(x):
        return mint.nn.functional.leaky_relu(x, negative_slope)
    return ops.grad(forward_func, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_leaky_relu_ext_std(mode):
    """
    Feature: Standard forward and backward features
    Description: Test standard forward and backward functionality of leaky_relu_ext
    Expectation: Expect correct result consistent with PyTorch
    """
    x = generate_random_input((2, 3, 4), np.float32)
    negative_slope = 0.01
    expect = torch.nn.functional.leaky_relu(torch.Tensor(x), negative_slope=negative_slope)
    output_grad = None

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = leaky_relu_ext_forward_func(ms.Tensor(x), negative_slope)
        if needs_backward(np.float32):
            output_grad = leaky_relu_ext_backward_func(ms.Tensor(x), negative_slope)
    else:
        def leaky_relu_func(x):
            return mint.nn.functional.leaky_relu(x, negative_slope)
        output = (jit(leaky_relu_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))
        if needs_backward(np.float32):
            def grad_func(x):
                return ops.grad(lambda y: mint.nn.functional.leaky_relu(y, negative_slope), (0,))(x)
            output_grad = (jit(grad_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms.Tensor(x))

    # Relaxed tolerance
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if output_grad is not None and needs_backward(np.float32):
        x_pt = torch.Tensor(x)
        x_pt.requires_grad = True
        out_pt = torch.nn.functional.leaky_relu(x_pt, negative_slope=negative_slope)
        grad_output = torch.ones_like(out_pt)
        out_pt.backward(grad_output)
        expect_grad = x_pt.grad
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.float16, "bfloat16"])
def test_leaky_relu_ext_dtype_coverage(mode, dtype):
    """
    Feature: Data type coverage test (including bf16)
    Description: Test leaky_relu_ext with various data types
    Expectation: Results match PyTorch implementation
    """
    x = generate_random_input((3, 3), dtype)
    negative_slope = 0.01

    if dtype == "bfloat16":
        ms_dtype = ms.bfloat16
        pt_dtype = torch.bfloat16
        x_ms = ms.Tensor(x, dtype=ms_dtype)
        x_pt = torch.tensor(x, dtype=pt_dtype)
    else:
        torch_dtype_map = {
            np.float32: torch.float32, np.float64: torch.float64,
            np.float16: torch.float16
        }
        pt_dtype = torch_dtype_map.get(dtype, torch.float32)
        x_ms = ms.Tensor(x)
        x_pt = torch.tensor(x, dtype=pt_dtype)

    expect = torch.nn.functional.leaky_relu(x_pt, negative_slope=negative_slope)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    output = leaky_relu_ext_forward_func(x_ms, negative_slope)

    # For bfloat16, convert back to float32 for comparison
    if dtype == "bfloat16":
        output_np = output.float().asnumpy()
        expect_np = expect.float().detach().numpy()
    else:
        output_np = output.asnumpy()
        expect_np = expect.detach().numpy()

    # Relaxed tolerance for all dtypes as requested
    allclose_nparray(expect_np, output_np, rtol=0, atol=0, equal_nan=True)

    # Backward test
    needs_grad = needs_backward(dtype) if dtype != "bfloat16" else True
    if needs_grad:
        x_pt.requires_grad = True
        out_pt = torch.nn.functional.leaky_relu(x_pt, negative_slope=negative_slope)
        grad_output = torch.ones_like(out_pt)
        out_pt.backward(grad_output)
        expect_grad = x_pt.grad

        if mode == 'pynative':
            output_grad = leaky_relu_ext_backward_func(x_ms, negative_slope)
        else:
            def grad_func(x):
                return ops.grad(lambda y: mint.nn.functional.leaky_relu(y, negative_slope), (0,))(x)
            output_grad = (jit(grad_func, backend="ms_backend", jit_level="O0"))(x_ms)

        if dtype == "bfloat16":
            out_grad_np = output_grad.float().asnumpy()
            exp_grad_np = expect_grad.float().detach().numpy()
        else:
            out_grad_np = output_grad.asnumpy()
            exp_grad_np = expect_grad.detach().numpy()

        allclose_nparray(exp_grad_np, out_grad_np, rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (), (1,), (5,), (3, 4), (2, 3, 4),
    (2, 2, 3, 4), (2, 2, 2, 3, 4), (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4), (2, 1, 2, 1, 2, 2, 3, 4)
])
def test_leaky_relu_ext_dimensions(mode, shape):
    """
    Feature: Dimension coverage test
    Description: Test leaky_relu_ext with 0D to 8D inputs (Forward + Backward)
    Expectation: Results match PyTorch implementation
    """
    x = generate_random_input(shape, np.float32)
    negative_slope = 0.01

    x_pt = torch.tensor(x)
    expect = torch.nn.functional.leaky_relu(x_pt, negative_slope=negative_slope)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = leaky_relu_ext_forward_func(ms.Tensor(x), negative_slope)
    else:
        def leaky_relu_func(x):
            return mint.nn.functional.leaky_relu(x, negative_slope)
        output = (jit(leaky_relu_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    assert output.shape == expect.shape

    # Backward Test
    if needs_backward(np.float32):
        x_pt.requires_grad = True
        out_pt = torch.nn.functional.leaky_relu(x_pt, negative_slope=negative_slope)
        out_pt.backward(torch.ones_like(out_pt))
        expect_grad = x_pt.grad

        if mode == 'pynative':
            output_grad = leaky_relu_ext_backward_func(ms.Tensor(x), negative_slope)
        else:
            def grad_func(x):
                return ops.grad(lambda y: mint.nn.functional.leaky_relu(y, negative_slope), (0,))(x)
            output_grad = (jit(grad_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(x))

        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('negative_slope', [0.01, 0.1, 0.2, -0.1])
def test_leaky_relu_ext_negative_slope_variants(mode, negative_slope):
    """
    Feature: Different negative slope values test
    Description: Test leaky_relu_ext with different negative slope values (Forward + Backward)
    Expectation: Results match PyTorch implementation
    """
    x = generate_random_input((2, 3, 4), np.float32)

    x_pt = torch.tensor(x)
    expect = torch.nn.functional.leaky_relu(x_pt, negative_slope=negative_slope)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = leaky_relu_ext_forward_func(ms.Tensor(x), negative_slope)
    else:
        def leaky_relu_func(x):
            return mint.nn.functional.leaky_relu(x, negative_slope)
        output = (jit(leaky_relu_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    # Backward Test
    if needs_backward(np.float32):
        x_pt.requires_grad = True
        out_pt = torch.nn.functional.leaky_relu(x_pt, negative_slope=negative_slope)
        out_pt.backward(torch.ones_like(out_pt))
        expect_grad = x_pt.grad

        if mode == 'pynative':
            output_grad = leaky_relu_ext_backward_func(ms.Tensor(x), negative_slope)
        else:
            def grad_func(x):
                return ops.grad(lambda y: mint.nn.functional.leaky_relu(y, negative_slope), (0,))(x)
            output_grad = (jit(grad_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(x))

        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_leaky_relu_ext_default_args(mode):
    """
    Feature: Default arguments test
    Description: Test leaky_relu_ext without providing negative_slope (Forward + Backward)
    Expectation: Results match PyTorch implementation with default slope (0.01)
    """
    x = generate_random_input((2, 3), np.float32)

    # PyTorch default is 0.01
    x_pt = torch.tensor(x)
    expect = torch.nn.functional.leaky_relu(x_pt)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = mint.nn.functional.leaky_relu(ms.Tensor(x))
    else:
        def leaky_relu_func(x):
            return mint.nn.functional.leaky_relu(x)
        output = (jit(leaky_relu_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    # Backward Test
    if needs_backward(np.float32):
        x_pt.requires_grad = True
        out_pt = torch.nn.functional.leaky_relu(x_pt)
        out_pt.backward(torch.ones_like(out_pt))
        expect_grad = x_pt.grad

        if mode == 'pynative':
            # Lambda needed to wrap op for grad
            def forward_default(in_x):
                return mint.nn.functional.leaky_relu(in_x)
            output_grad = ops.grad(forward_default, (0,))(ms.Tensor(x))
        else:
            def grad_func(x):
                # for the graph compiler. Passing the function directly fails in JIT.
                def forward(y):
                    return mint.nn.functional.leaky_relu(y)
                return ops.grad(forward, (0,))(x)
            output_grad = (jit(grad_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(x))

        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'large', 'small'])
def test_leaky_relu_ext_special_values(mode, special_type):
    """
    Feature: Special value handling test
    Description: Test leaky_relu_ext with inf, nan, large and small values (Forward + Backward)
    Expectation: Results match PyTorch implementation
    """
    x = generate_special_input((2, 3, 4), np.float32, special_type)
    negative_slope = 0.01

    x_pt = torch.tensor(x)
    expect = torch.nn.functional.leaky_relu(x_pt, negative_slope=negative_slope)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = leaky_relu_ext_forward_func(ms.Tensor(x), negative_slope)
    else:
        def leaky_relu_func(x):
            return mint.nn.functional.leaky_relu(x, negative_slope)
        output = (jit(leaky_relu_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    # Backward Test
    if needs_backward(np.float32):
        x_pt.requires_grad = True
        out_pt = torch.nn.functional.leaky_relu(x_pt, negative_slope=negative_slope)
        out_pt.backward(torch.ones_like(out_pt))
        expect_grad = x_pt.grad

        if mode == 'pynative':
            output_grad = leaky_relu_ext_backward_func(ms.Tensor(x), negative_slope)
        else:
            def grad_func(x):
                return ops.grad(lambda y: mint.nn.functional.leaky_relu(y, negative_slope), (0,))(x)
            output_grad = (jit(grad_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(x))

        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_leaky_relu_ext_empty_tensor(mode):
    """
    Feature: Empty tensor handling test
    Description: Test leaky_relu_ext with empty tensor input (Forward + Backward)
    Expectation: Results match PyTorch implementation
    """
    shapes = [(0,), (2, 0), (0, 3, 4)]
    negative_slope = 0.01

    for shape in shapes:
        x = generate_random_input(shape, np.float32)

        x_pt = torch.tensor(x)
        expect = torch.nn.functional.leaky_relu(x_pt, negative_slope=negative_slope)

        if mode == 'pynative':
            ms.context.set_context(mode=ms.PYNATIVE_MODE)
            output = leaky_relu_ext_forward_func(ms.Tensor(x), negative_slope)
        else:
            def leaky_relu_func(x):
                return mint.nn.functional.leaky_relu(x, negative_slope)
            output = (jit(leaky_relu_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms.Tensor(x))

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

        # Backward Test
        if needs_backward(np.float32):
            x_pt.requires_grad = True
            out_pt = torch.nn.functional.leaky_relu(x_pt, negative_slope=negative_slope)
            out_pt.backward(torch.ones_like(out_pt))
            expect_grad = x_pt.grad

            if mode == 'pynative':
                output_grad = leaky_relu_ext_backward_func(ms.Tensor(x), negative_slope)
            else:
                def grad_func(x):
                    return ops.grad(lambda y: mint.nn.functional.leaky_relu(y, negative_slope), (0,))(x)
                output_grad = (jit(grad_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(x))

            allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_leaky_relu_ext_non_contiguous(mode):
    """
    Feature: Non-contiguous tensor support test
    Description: Test leaky_relu_ext with non-contiguous tensor input (Forward + Backward)
    Expectation: Results match PyTorch implementation
    """
    x = generate_random_input((2, 3, 4), np.float32)
    negative_slope = 0.01

    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)

    expect = torch.nn.functional.leaky_relu(pt_x, negative_slope=negative_slope)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = leaky_relu_ext_forward_func(ms_x, negative_slope)
    else:
        def leaky_relu_func(x):
            return mint.nn.functional.leaky_relu(x, negative_slope)
        output = (jit(leaky_relu_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    # Backward Test
    if needs_backward(np.float32):
        pt_x.requires_grad = True
        out_pt = torch.nn.functional.leaky_relu(pt_x, negative_slope=negative_slope)
        out_pt.backward(torch.ones_like(out_pt))
        expect_grad = pt_x.grad

        if mode == 'pynative':
            output_grad = leaky_relu_ext_backward_func(ms_x, negative_slope)
        else:
            def grad_func(x):
                return ops.grad(lambda y: mint.nn.functional.leaky_relu(y, negative_slope), (0,))(x)
            output_grad = (jit(grad_func, backend="ms_backend", jit_level="O0"))(ms_x)

        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_leaky_relu_ext_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test direct call to mint.nn.functional.leaky_relu functional interface (Forward + Backward)
    Expectation: Proper functionality and correct results
    """
    x = generate_random_input((2, 3), np.float32)
    negative_slope = 0.01

    x_pt = torch.tensor(x)
    expect = torch.nn.functional.leaky_relu(x_pt, negative_slope=negative_slope)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    output = mint.nn.functional.leaky_relu(ms.Tensor(x), negative_slope)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    # Backward Test
    if needs_backward(np.float32):
        x_pt.requires_grad = True
        out_pt = torch.nn.functional.leaky_relu(x_pt, negative_slope=negative_slope)
        out_pt.backward(torch.ones_like(out_pt))
        expect_grad = x_pt.grad

        if mode == 'pynative':
            output_grad = leaky_relu_ext_backward_func(ms.Tensor(x), negative_slope)
        else:
            def grad_func(x):
                return ops.grad(lambda y: mint.nn.functional.leaky_relu(y, negative_slope), (0,))(x)
            output_grad = (jit(grad_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(x))

        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_leaky_relu_ext_vmap():
    """
    Feature: Vmap support test
    Description: Test leaky_relu_ext with vmap for various batch sizes (Forward + Backward)
    Expectation: Results match execution without vmap (loop)
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    negative_slope = 0.01

    batch_sizes = [8, 16, 32, 64, 128]

    for b in batch_sizes:
        x_np = generate_random_input((b, 3, 4), np.float32)
        x_ms = ms.Tensor(x_np)

        x_pt = torch.tensor(x_np)
        x_pt.requires_grad = True
        expect = torch.nn.functional.leaky_relu(x_pt, negative_slope=negative_slope)

        # Forward Vmap
        def forward_single(in_x):
            return mint.nn.functional.leaky_relu(in_x, negative_slope)

        vmap_leaky_relu = ops.vmap(forward_single, in_axes=0, out_axes=0)
        output = vmap_leaky_relu(x_ms)

        allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

        # Backward Vmap
        if needs_backward(np.float32):
            expect.backward(torch.ones_like(expect))
            expect_grad = x_pt.grad

            grad_single = ops.grad(forward_single, (0,))
            vmap_grad = ops.vmap(grad_single, in_axes=0, out_axes=0)
            output_grad = vmap_grad(x_ms)

            allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_leaky_relu_ext_dynamic_shape():
    """
    Feature: Dynamic Shape support
    Description: Test with dynamic shapes in Graph mode (Forward + Backward)
    Expectation: Operator handles varying shapes correctly
    """
    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    negative_slope = 0.01

    class Net(ms.nn.Cell):
        def construct(self, x):
            return mint.nn.functional.leaky_relu(x, negative_slope)

    net = Net()
    x_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)
    net.set_inputs(x_dyn)

    # Use a Cell for Grad to allow set_inputs
    class GradNet(ms.nn.Cell):
        def __init__(self, network):
            super().__init__()
            self.grad = ops.grad(network, (0,))
        def construct(self, x):
            return self.grad(x)

    grad_net = GradNet(net)
    grad_net.set_inputs(x_dyn)

    # Test Case 1
    shape1 = (3, 4)
    x1_np = generate_random_input(shape1, np.float32)
    x1 = ms.Tensor(x1_np)
    out1 = net(x1)

    x1_pt = torch.tensor(x1_np, requires_grad=True)
    exp1 = torch.nn.functional.leaky_relu(x1_pt, negative_slope=negative_slope)
    allclose_nparray(exp1.detach().numpy(), out1.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if needs_backward(np.float32):
        exp1.backward(torch.ones_like(exp1))
        out_grad1 = grad_net(x1)
        allclose_nparray(x1_pt.grad.detach().numpy(), out_grad1.asnumpy(), rtol=0, atol=0, equal_nan=True)

    # Test Case 2
    shape2 = (5, 6)
    x2_np = generate_random_input(shape2, np.float32)
    x2 = ms.Tensor(x2_np)
    out2 = net(x2)

    x2_pt = torch.tensor(x2_np, requires_grad=True)
    exp2 = torch.nn.functional.leaky_relu(x2_pt, negative_slope=negative_slope)
    allclose_nparray(exp2.detach().numpy(), out2.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if needs_backward(np.float32):
        exp2.backward(torch.ones_like(exp2))
        out_grad2 = grad_net(x2)
        allclose_nparray(x2_pt.grad.detach().numpy(), out_grad2.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_leaky_relu_ext_large_tensors(mode):
    """
    Feature: Large tensor handling test
    Description: Test mint.nn.functional.leaky_relu with large tensors (Forward + Backward)
    Expectation: Expect correct results
    """
    x = generate_random_input((100, 50), np.float32)
    negative_slope = 0.01

    x_pt = torch.tensor(x)
    expect = torch.nn.functional.leaky_relu(x_pt, negative_slope=negative_slope)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = leaky_relu_ext_forward_func(ms.Tensor(x), negative_slope)
    else:
        def leaky_relu_func(x):
            return mint.nn.functional.leaky_relu(x, negative_slope)
        output = (jit(leaky_relu_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    # Backward Test
    if needs_backward(np.float32):
        x_pt.requires_grad = True
        out_pt = torch.nn.functional.leaky_relu(x_pt, negative_slope=negative_slope)
        out_pt.backward(torch.ones_like(out_pt))
        expect_grad = x_pt.grad

        if mode == 'pynative':
            output_grad = leaky_relu_ext_backward_func(ms.Tensor(x), negative_slope)
        else:
            def grad_func(x):
                return ops.grad(lambda y: mint.nn.functional.leaky_relu(y, negative_slope), (0,))(x)
            output_grad = (jit(grad_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(x))

        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
