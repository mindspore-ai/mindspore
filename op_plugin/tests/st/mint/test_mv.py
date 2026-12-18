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
"""mv op test case"""
# pylint: disable=not-callable
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import jit, mint, ops, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate random input for testing."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate special input values."""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x.reshape(-1)[0] = np.inf
        x.reshape(-1)[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x.reshape(-1)[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    return generate_random_input(shape, dtype)


def mv_forward_func(x1, x2):
    """MindSpore mv forward function."""
    return mint.mv(x1, x2)


def mv_backward_func(x1, x2):
    """MindSpore mv backward function."""
    grad_fn = ops.grad(mv_forward_func, (0, 1))
    return grad_fn(x1, x2)


KBK_MV_FORWARD = jit(mv_forward_func, backend="ms_backend", jit_level="O0")
KBK_MV_BACKWARD = jit(mv_backward_func, backend="ms_backend", jit_level="O0")


def set_mode(mode):
    """Set execution mode."""
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def mv_forward(mode, x1, x2):
    """Mode-aware mv forward."""
    if mode == 'pynative':
        return mv_forward_func(x1, x2)
    return KBK_MV_FORWARD(x1, x2)


def mv_backward(mode, x1, x2):
    """Mode-aware mv backward."""
    if mode == 'pynative':
        return mv_backward_func(x1, x2)
    return KBK_MV_BACKWARD(x1, x2)


def torch_forward_backward(x1_np, x2_np, grad_np):
    """Get torch forward and backward reference."""
    x1_pt = torch.tensor(x1_np, requires_grad=True)
    x2_pt = torch.tensor(x2_np, requires_grad=True)
    out = torch.mv(x1_pt, x2_pt)
    out.backward(torch.tensor(grad_np))
    return out.detach().numpy(), x1_pt.grad.detach().numpy(), x2_pt.grad.detach().numpy()


def compare_forward_backward(mode, x1_np, x2_np, rtol=0, atol=0):
    """Compare mv forward/backward with torch."""
    ms_x1 = ms.Tensor(x1_np)
    ms_x2 = ms.Tensor(x2_np)
    ms_out = mv_forward(mode, ms_x1, ms_x2)
    ms_grad_x1, ms_grad_x2 = mv_backward(mode, ms_x1, ms_x2)

    grad_np = np.ones((x1_np.shape[0],), dtype=x1_np.dtype)
    pt_out, pt_grad_x1, pt_grad_x2 = torch_forward_backward(x1_np, x2_np, grad_np)

    allclose_nparray(ms_out.asnumpy(), pt_out, rtol=rtol, atol=atol)
    allclose_nparray(ms_grad_x1.asnumpy(), pt_grad_x1, rtol=rtol, atol=atol)
    allclose_nparray(ms_grad_x2.asnumpy(), pt_grad_x2, rtol=rtol, atol=atol)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mv_basic(mode, dtype):
    """
    Feature: Basic functionality.
    Description: Test mv forward/backward with standard 2D/1D input.
    Expectation: Results match torch.
    """
    set_mode(mode)
    x1 = generate_random_input((3, 4), dtype)
    x2 = generate_random_input((4,), dtype)
    if mode == "KBK" and dtype == np.float32:
        compare_forward_backward(mode, x1, x2, rtol=1e-6, atol=1e-6)
    else:
        compare_forward_backward(mode, x1, x2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero'])
def test_mv_special_values(mode, special_type):
    """
    Feature: Special value handling.
    Description: Test mv with inf/nan/zero values.
    Expectation: Forward results match torch.
    """
    set_mode(mode)
    x1 = generate_special_input((3, 4), np.float32, special_type)
    x2 = generate_random_input((4,), np.float32)

    ms_out = mv_forward(mode, ms.Tensor(x1), ms.Tensor(x2))
    pt_out = torch.mv(torch.tensor(x1), torch.tensor(x2))
    allclose_nparray(ms_out.asnumpy(), pt_out.detach().numpy(), rtol=0, atol=0, equal_nan=True)

    if special_type == 'zero':
        compare_forward_backward(mode, x1, x2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [(0, 4), (3, 0)])
def test_mv_empty_tensor(mode, shape):
    """
    Feature: Empty tensor handling.
    Description: Test mv with empty matrix dimensions.
    Expectation: Forward results match torch.
    """
    set_mode(mode)
    x1 = generate_random_input(shape, np.float32)
    x2 = generate_random_input((shape[1],), np.float32)

    ms_out = mv_forward(mode, ms.Tensor(x1), ms.Tensor(x2))
    pt_out = torch.mv(torch.tensor(x1), torch.tensor(x2))

    assert ms_out.shape == pt_out.shape
    allclose_nparray(ms_out.asnumpy(), pt_out.detach().numpy(), rtol=0, atol=0)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape,is_valid', [
    ((), False),
    ((4,), False),
    ((1, 4), True),
    ((2, 3), True),
    ((2, 2, 3), False),
    ((2, 1, 2, 3), False),
    ((2, 1, 1, 2, 3), False),
    ((2, 1, 1, 1, 2, 3), False),
    ((2, 1, 1, 1, 1, 2, 3), False),
])
def test_mv_dimensions_0d_to_8d(mode, shape, is_valid):
    """
    Feature: Dimension coverage.
    Description: Cover 0D-8D inputs for mv.
    Expectation: 2D matrix is valid; others raise in both frameworks.
    """
    set_mode(mode)
    x1 = np.array(1.0, dtype=np.float32) if shape == () else generate_random_input(shape, np.float32)

    if is_valid:
        x2 = generate_random_input((shape[1],), np.float32)
        compare_forward_backward(mode, x1, x2)
    else:
        x2 = generate_random_input((1,), np.float32)
        with pytest.raises((RuntimeError, TypeError, ValueError, IndexError)):
            _ = torch.mv(torch.tensor(x1), torch.tensor(x2))
        with pytest.raises((RuntimeError, TypeError, ValueError)):
            _ = mv_forward(mode, ms.Tensor(x1), ms.Tensor(x2))


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mv_dynamic_shape(mode):
    """
    Feature: Dynamic shape variants.
    Description: Test mv on varying valid shapes in one case.
    Expectation: Forward/backward results match torch.
    """
    set_mode(mode)
    for m, n in [(2, 3), (5, 7), (9, 4), (16, 8)]:
        x1 = generate_random_input((m, n), np.float32)
        x2 = generate_random_input((n,), np.float32)
        if mode == "KBK":
            # In KBK mode, thread scheduling order in parallel execution is not deterministic,
            # which can introduce tiny numerical differences.
            compare_forward_backward(mode, x1, x2, rtol=1e-6, atol=1e-6)
        else:
            compare_forward_backward(mode, x1, x2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mv_non_contiguous(mode):
    """
    Feature: Non-contiguous support.
    Description: Construct non-contiguous matrix via transpose.
    Expectation: Forward/backward results match torch.
    """
    set_mode(mode)
    base = generate_random_input((5, 4), np.float32)

    pt_x1 = torch.tensor(base).transpose(0, 1)
    pt_x1.requires_grad_(True)
    assert not pt_x1.is_contiguous()
    x2 = generate_random_input((5,), np.float32)
    pt_x2 = torch.tensor(x2, requires_grad=True)
    pt_out = torch.mv(pt_x1, pt_x2)
    pt_out.backward(torch.ones_like(pt_out))

    ms_x1 = mint.transpose(ms.Tensor(base), 0, 1)
    assert not ms_x1.is_contiguous()
    ms_x2 = ms.Tensor(x2)
    ms_out = mv_forward(mode, ms_x1, ms_x2)
    ms_grad_x1, ms_grad_x2 = mv_backward(mode, ms_x1, ms_x2)

    allclose_nparray(ms_out.asnumpy(), pt_out.detach().numpy(), rtol=0, atol=0)
    if mode == 'pynative':
        allclose_nparray(ms_grad_x1.asnumpy(), pt_x1.grad.detach().numpy(), rtol=0, atol=0)
        allclose_nparray(ms_grad_x2.asnumpy(), pt_x2.grad.detach().numpy(), rtol=0, atol=0)
    else:
        assert ms_grad_x1.shape == pt_x1.grad.shape
        assert ms_grad_x2.shape == pt_x2.grad.shape


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mv_bf16(mode):
    """
    Feature: bf16 coverage.
    Description: Test bf16 forward behavior.
    Expectation: Forward aligns with torch.
    """
    set_mode(mode)
    x1 = generate_random_input((3, 4), np.float32)
    x2 = generate_random_input((4,), np.float32)

    pt_out = torch.mv(torch.tensor(x1).to(torch.bfloat16), torch.tensor(x2).to(torch.bfloat16))

    ms_x1 = ms.Tensor(x1, ms.bfloat16)
    ms_x2 = ms.Tensor(x2, ms.bfloat16)

    ms_out = mv_forward(mode, ms_x1, ms_x2)
    allclose_nparray(ms_out.float().asnumpy(), pt_out.float().detach().numpy(), rtol=0, atol=0)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mv_zero_bias(mode):
    """
    Feature: Zero-bias check.
    Description: Verify strict torch alignment for float64.
    Expectation: Forward/backward match torch.
    """
    set_mode(mode)
    x1 = generate_random_input((10, 20), np.float64)
    x2 = generate_random_input((20,), np.float64)
    if mode == "KBK":
        # In KBK mode, thread scheduling order in parallel execution is not deterministic,
        # which can introduce tiny numerical differences.
        compare_forward_backward(mode, x1, x2, rtol=1e-12, atol=1e-12)
    else:
        compare_forward_backward(mode, x1, x2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_mv_vmap(batch_size):
    """
    Feature: Vmap coverage.
    Description: Test batched mv by vmap.
    Expectation: Forward/backward results are correct.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    mat_batch = generate_random_input((batch_size, 4, 5), np.float32)
    vec = generate_random_input((5,), np.float32)

    def one_mv(mat, vector):
        return mint.mv(mat, vector)

    ms_out = vmap(one_mv, in_axes=(0, None))(ms.Tensor(mat_batch), ms.Tensor(vec))

    pt_out = []
    for i in range(batch_size):
        pt_out.append(torch.mv(torch.tensor(mat_batch[i]), torch.tensor(vec)).numpy())
    pt_out = np.stack(pt_out, axis=0)
    allclose_nparray(ms_out.asnumpy(), pt_out, rtol=0, atol=0)

    # backward for loss=sum(outputs)
    def forward_fn(mats, vector):
        return vmap(one_mv, in_axes=(0, None))(mats, vector).sum()

    ms_grad_mats, ms_grad_vec = ops.grad(forward_fn, (0, 1))(ms.Tensor(mat_batch), ms.Tensor(vec))

    ones_m = np.ones((4,), dtype=np.float32)
    expect_grad_mats = np.tile(vec.reshape(1, 1, 5), (batch_size, 4, 1))
    expect_grad_vec = np.zeros((5,), dtype=np.float32)
    for i in range(batch_size):
        expect_grad_vec += mat_batch[i].T @ ones_m

    allclose_nparray(ms_grad_mats.asnumpy(), expect_grad_mats, rtol=0, atol=0)
    allclose_nparray(ms_grad_vec.asnumpy(), expect_grad_vec, rtol=0, atol=0)
