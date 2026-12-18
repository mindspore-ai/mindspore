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
""" sub_ op test case """
import random
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, jit, mint
import torch
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate random input data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_scalar_input():
    """Generate random scalar input."""
    return random.random()


def generate_ones_grad(shape, dtype):
    """Generate gradient input with all ones."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, other, alpha=1):
    """Generate expected forward output for inplace sub using PyTorch."""
    x = x * 1
    x.sub_(other, alpha=alpha)
    return x


def generate_expect_backward_output(x, other, grad, alpha=1):
    """Generate expected backward output for inplace sub using PyTorch."""
    x.requires_grad = True
    x_new = x * 1
    out = x_new.sub_(other, alpha=alpha)
    out.backward(grad)
    dx = x.grad
    return dx


def sub__forward_func(x, other, alpha=1):
    """MindSpore forward function for sub_."""
    x = x * 1
    return x.sub_(other, alpha=alpha)


def sub__backward_func(x, other, alpha=1):
    """MindSpore backward function for sub_."""
    return ops.grad(sub__forward_func, (0,))(x, other, alpha)


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sub__std(mode):
    """
    Feature: standard forward, backward features for sub_.
    Description: test function sub_ with tensor inputs.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(
        torch.Tensor(x), torch.Tensor(other)
    )

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(other), torch.Tensor(grad)
    )

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        result = sub__forward_func(ms.Tensor(x), ms.Tensor(other))
        output_grad = sub__backward_func(ms.Tensor(x), ms.Tensor(other))
    else:
        result = jit(
            sub__forward_func, backend="ms_backend", jit_level="O0"
        )(ms.Tensor(x), ms.Tensor(other))
        output_grad = jit(
            sub__backward_func, backend="ms_backend", jit_level="O0"
        )(ms.Tensor(x), ms.Tensor(other))

    allclose_nparray(
        expect.detach().numpy(), result.asnumpy(), equal_nan=True
    )
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
    essential_mark='essential'
)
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
def test_subs__dimensions(mode, shape):
    """
    Feature: dimension coverage for sub_ operator with scalar.
    Description: test sub_ with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input(shape, np.float32)
    other = 0.5
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, other)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, other, torch.Tensor(grad)
    )
    ms_x = ms.Tensor(x, dtype=ms.float32)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        result = sub__forward_func(ms_x, other)
        output_grad = sub__backward_func(ms_x, other)
    else:
        result = jit(
            sub__forward_func, backend="ms_backend", jit_level="O0"
        )(ms_x, other)
        output_grad = jit(
            sub__backward_func, backend="ms_backend", jit_level="O0"
        )(ms_x, other)
    allclose_nparray(
        expect.detach().numpy(), result.asnumpy(), equal_nan=True
    )
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_subs__empty_tensor(mode):
    """
    Feature: empty tensor handling for sub_ operator with scalar.
    Description: test sub_ with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shapes = [(0,), (2, 0), (0, 3, 4)]
    other = 0.5
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        torch_x = torch.Tensor(x)
        expect = generate_expect_forward_output(torch_x, other)
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, other, torch.Tensor(grad)
        )
        ms_x = ms.Tensor(x)
        if mode == 'pynative':
            result = sub__forward_func(ms_x, other)
            output_grad = sub__backward_func(ms_x, other)
        else:
            result = jit(
                sub__forward_func, backend="ms_backend", jit_level="O0"
            )(ms_x, other)
            output_grad = jit(
                sub__backward_func, backend="ms_backend", jit_level="O0"
            )(ms_x, other)
        assert result.shape == expect.shape
        allclose_nparray(
            expect.detach().numpy(), result.asnumpy(), equal_nan=True
        )
        allclose_nparray(
            expect_grad.detach().numpy(), output_grad.asnumpy(),
            equal_nan=True
        )


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_subs__non_contiguous(mode):
    """
    Feature: non-contiguous input support for sub_ operator with scalar.
    Description: test sub_ with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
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

    other = 0.5
    expect = generate_expect_forward_output(pt_x, other)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        pt_x, other, torch.Tensor(grad)
    )

    ms_x_base = ms.Tensor(x)
    ms_x_view = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x_view.is_contiguous()
    if mode == 'pynative':
        result = sub__forward_func(ms_x_view, other)
        output_grad = sub__backward_func(ms_x_view, other)
    else:
        result = jit(
            sub__forward_func, backend="ms_backend", jit_level="O0"
        )(ms_x_view, other)
        output_grad = jit(
            sub__backward_func, backend="ms_backend", jit_level="O0"
        )(ms_x_view, other)
    allclose_nparray(
        expect.detach().numpy(), result.asnumpy(), equal_nan=True
    )
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_subs__std(mode):
    """
    Feature: standard forward, backward features for sub_ with scalar.
    Description: test function sub_ with tensor and scalar inputs.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_scalar_input()
    expect = generate_expect_forward_output(torch.Tensor(x), other)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), other, torch.Tensor(grad)
    )

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        result = sub__forward_func(ms.Tensor(x), other)
        output_grad = sub__backward_func(ms.Tensor(x), other)
    else:
        result = jit(
            sub__forward_func, backend="ms_backend", jit_level="O0"
        )(ms.Tensor(x), other)
        output_grad = jit(
            sub__backward_func, backend="ms_backend", jit_level="O0"
        )(ms.Tensor(x), other)

    allclose_nparray(
        expect.detach().numpy(), result.asnumpy(), equal_nan=True
    )
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sub__with_alpha(mode):
    """
    Feature: standard forward, backward features for sub_ with alpha.
    Description: test function sub_ with tensor inputs and alpha parameter.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_random_input((2, 3, 4), np.float32)
    alpha = 2.0
    expect = generate_expect_forward_output(
        torch.Tensor(x), torch.Tensor(other), alpha=alpha
    )

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(other), torch.Tensor(grad), alpha=alpha
    )

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        result = sub__forward_func(
            ms.Tensor(x), ms.Tensor(other), alpha=alpha
        )
        output_grad = sub__backward_func(
            ms.Tensor(x), ms.Tensor(other), alpha=alpha
        )
    else:
        result = jit(
            sub__forward_func, backend="ms_backend", jit_level="O0"
        )(ms.Tensor(x), ms.Tensor(other), alpha)
        output_grad = jit(
            sub__backward_func, backend="ms_backend", jit_level="O0"
        )(ms.Tensor(x), ms.Tensor(other), alpha)

    allclose_nparray(
        expect.detach().numpy(), result.asnumpy(), equal_nan=True
    )
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_subs__with_alpha(mode):
    """
    Feature: standard forward, backward for sub_ with scalar and alpha.
    Description: test function sub_ with tensor and scalar inputs and alpha.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_scalar_input()
    alpha = 2.0
    expect = generate_expect_forward_output(
        torch.Tensor(x), other, alpha=alpha
    )

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), other, torch.Tensor(grad), alpha=alpha
    )

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        result = sub__forward_func(ms.Tensor(x), other, alpha=alpha)
        output_grad = sub__backward_func(ms.Tensor(x), other, alpha=alpha)
    else:
        result = jit(
            sub__forward_func, backend="ms_backend", jit_level="O0"
        )(ms.Tensor(x), other, alpha)
        output_grad = jit(
            sub__backward_func, backend="ms_backend", jit_level="O0"
        )(ms.Tensor(x), other, alpha)

    allclose_nparray(
        expect.detach().numpy(), result.asnumpy(), equal_nan=True
    )
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
])
def test_sub_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for sub_ operator.
    Description: test sub_ with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 3), dtype)
    other = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    torch_other = torch.tensor(
        other, dtype=torch_dtype_map.get(dtype, torch.float32)
    )
    expect = generate_expect_forward_output(torch_x, torch_other)

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)
    result = sub__forward_func(ms_x, ms_other)
    allclose_nparray(
        expect.detach().numpy(), result.asnumpy(),
        rtol=4e-8, atol=4e-8, equal_nan=True
    )

    # Only test backward for float types except float16
    if np.issubdtype(dtype, np.floating) and dtype != np.float16:
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, torch_other, torch.Tensor(grad)
        )
        output_grad = sub__backward_func(ms_x, ms_other)
        allclose_nparray(
            expect_grad.detach().numpy(), output_grad.asnumpy(),
            rtol=4e-8, atol=4e-8, equal_nan=True
        )


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
])
def test_subs_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for sub_ operator with scalar.
    Description: test sub_ with tensor and scalar inputs for various dtypes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 3), dtype)
    if np.issubdtype(dtype, np.integer):
        other = int(np.random.randint(1, 5))
    else:
        other = generate_scalar_input()
    torch_dtype_map = {
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x, other)

    ms_x = ms.Tensor(x)
    result = sub__forward_func(ms_x, other)
    allclose_nparray(
        expect.detach().numpy(), result.asnumpy(),
        rtol=4e-8, atol=4e-8, equal_nan=True
    )

    if np.issubdtype(dtype, np.floating) and dtype != np.float16:
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, other, torch.Tensor(grad)
        )
        output_grad = sub__backward_func(ms_x, other)
        allclose_nparray(
            expect_grad.detach().numpy(), output_grad.asnumpy(),
            rtol=4e-8, atol=4e-8, equal_nan=True
        )


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize(
    'special_type', ['inf', 'nan', 'zero', 'large', 'small']
)
def test_subs_special_values(mode, special_type):
    """
    Feature: special value handling for sub_ operator with scalar.
    Description: test sub_ with special values in input tensor.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Reuse special input patterns similar to fill_ tests
    def generate_special_input(shape, dtype, stype):
        """Generate test data."""
        if stype == "inf":
            x = np.ones(shape, dtype=dtype)
            x[0] = np.inf
            x[-1] = -np.inf
            return x
        if stype == "nan":
            x = np.ones(shape, dtype=dtype)
            x[0] = np.nan
            return x
        if stype == "zero":
            return np.zeros(shape, dtype=dtype)
        if stype == "large":
            return np.random.uniform(1e6, 1e9, shape).astype(dtype)
        if stype == "small":
            return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
        return generate_random_input(shape, dtype)

    x = generate_special_input((2, 3, 4), np.float32, special_type)
    other = 0.5
    expect = generate_expect_forward_output(torch.Tensor(x), other)

    ms_x = ms.Tensor(x)
    result = sub__forward_func(ms_x, other)
    allclose_nparray(
        expect.detach().numpy(), result.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sub_broadcast_tensor(mode):
    """
    Feature: broadcast support for sub_ operator.
    Description: test sub_ with broadcastable tensor shapes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_random_input((1, 3, 1), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_other = torch.tensor(other, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, torch_other)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, torch_other, torch.Tensor(grad)
    )

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)
    result = sub__forward_func(ms_x, ms_other)
    output_grad = sub__backward_func(ms_x, ms_other)
    allclose_nparray(
        expect.detach().numpy(), result.asnumpy(), equal_nan=True
    )
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sub_broadcast_scalar_tensor(mode):
    """
    Feature: broadcast support for sub_ operator with scalar tensor.
    Description: test sub_ when subtrahend is 0D tensor (scalar tensor).
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    other = np.array(0.5, dtype=np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_other = torch.tensor(other, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, torch_other)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, torch_other, torch.Tensor(grad)
    )

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)
    result = sub__forward_func(ms_x, ms_other)
    output_grad = sub__backward_func(ms_x, ms_other)
    allclose_nparray(
        expect.detach().numpy(), result.asnumpy(), equal_nan=True
    )
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )
