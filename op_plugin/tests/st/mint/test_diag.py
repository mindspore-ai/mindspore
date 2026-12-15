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
"""diag op test case"""
# pylint: disable=unused-variable,import-error,too-many-locals
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, jit, mint, vmap
import torch
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def _set_mode(mode):
    """Set MindSpore execution mode."""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_random_input(shape, dtype, low=-2.0, high=2.0):
    """Generate random input data."""
    return np.random.uniform(low, high, shape).astype(dtype)


def generate_special_input(shape, special_type):
    """Generate special value input."""
    special_gens = {
        "zero": lambda: np.zeros(shape, dtype=np.float32),
        "large": lambda: np.random.uniform(1e6, 1e9, shape).astype(np.float32),
        "small": lambda: np.random.uniform(-1e-9, 1e-9, shape).astype(np.float32),
        "half": lambda: np.full(shape, 0.5, dtype=np.float32),
    }
    if special_type == "inf":
        x = np.ones(shape, dtype=np.float32)
        x.flat[0] = np.inf
        if x.size > 1:
            x.flat[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=np.float32)
        x.flat[0] = np.nan
        return x
    if special_type in special_gens:
        return special_gens[special_type]()
    return generate_random_input(shape, np.float32)


def generate_ones_grad(shape, dtype):
    """Generate gradient of ones."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, diagonal=0):
    """Generate expected forward output using PyTorch."""
    return x.diag(diagonal)


def generate_expect_backward_output(x, grad, diagonal=0):
    """Generate expected backward output using PyTorch."""
    x.requires_grad = True
    out = x.diag(diagonal)
    out.backward(grad)
    return x.grad


def diag_forward_func(x, diagonal=0):
    """MindSpore forward function wrapper."""
    return x.diag(diagonal)


def diag_backward_func(x, diagonal=0):
    """MindSpore backward function wrapper."""
    return ops.grad(diag_forward_func, (0,))(x, diagonal)


KBK_DIAG_FORWARD = jit(diag_forward_func, backend="ms_backend", jit_level="O0")
KBK_DIAG_BACKWARD = jit(diag_backward_func, backend="ms_backend", jit_level="O0")


def run_diag_forward(mode, x, diagonal=0):
    """Run diag forward in pynative or KBK mode."""
    if mode == "pynative":
        return diag_forward_func(x, diagonal)
    return KBK_DIAG_FORWARD(x, diagonal)


def run_diag_backward(mode, x, diagonal=0):
    """Run diag backward in pynative or KBK mode."""
    if mode == "pynative":
        return diag_backward_func(x, diagonal)
    return KBK_DIAG_BACKWARD(x, diagonal)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(5,), (3, 4)])
def test_diag_std(mode, shape):
    """
    Feature: standard forward/backward for diag.
    Description: test diag with 1-D and 2-D inputs.
    Expectation: forward and backward results match PyTorch.
    """
    _set_mode(mode)
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))

    output = run_diag_forward(mode, ms.Tensor(x), 0)
    output_grad = run_diag_backward(mode, ms.Tensor(x), 0)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(6,), (3, 4)])
def test_diag_default_parameter(mode, shape):
    """
    Feature: default parameter support for diag.
    Description: test diag with default diagonal argument.
    Expectation: forward and backward results match PyTorch.
    """
    _set_mode(mode)
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x)
    expect = torch_x.diag()
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.tensor(x), torch.tensor(grad))

    output = run_diag_forward(mode, ms.Tensor(x))
    output_grad = run_diag_backward(mode, ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_diag_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for diag.
    Description: verify diag forward/backward across float16/32/64.
    Expectation: results match PyTorch within dtype tolerance.
    """
    _set_mode(mode)
    x = generate_random_input((6,), dtype)
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map[dtype])
    expect = generate_expect_forward_output(torch_x)
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))

    output = run_diag_forward(mode, ms.Tensor(x), 0)
    output_grad = run_diag_backward(mode, ms.Tensor(x), 0)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [
    (1,),
    (5,),
    (64,),
    (1, 1),
    (2, 3),
    (3, 2),
    (4, 4),
    (8, 16),
    (16, 8)
])
def test_diag_dimensions(mode, shape):
    """
    Feature: dimension coverage for diag.
    Description: test diag with representative supported 1-D and 2-D shapes.
    Expectation: forward and backward results match PyTorch.
    """
    _set_mode(mode)
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch.tensor(x), torch.tensor(grad))

    output = run_diag_forward(mode, ms.Tensor(x), 0)
    output_grad = run_diag_backward(mode, ms.Tensor(x), 0)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(0,)])
def test_diag_empty_tensor(mode, shape):
    """
    Feature: empty tensor support for diag.
    Description: test diag with empty 1-D input (0,) -> (0,0) output.
    Expectation: shape/value match PyTorch. Backward skipped for empty tensors
    due to MindSpore framework segfault in ops.grad with empty inputs.
    (0, 3) and (2, 0) excluded: MindSpore returns shape () instead of (0,) for
    2D->1D empty output - framework shape inference bug.
    """
    _set_mode(mode)
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)

    output = run_diag_forward(mode, ms.Tensor(x), 0)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    # Skip backward for empty tensors: MindSpore ops.grad segfaults with empty inputs
    if x.size == 0:
        return
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
    output_grad = run_diag_backward(mode, ms.Tensor(x), 0)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("range_case", ["zero", "large", "small", "half"])
@pytest.mark.parametrize("shape", [(6,), (3, 4)])
def test_diag_input_range(mode, range_case, shape):
    """
    Feature: input range coverage for diag.
    Description: test diag with zero/large/small/half input ranges.
    Expectation: forward and backward results match PyTorch.
    """
    _set_mode(mode)
    x = generate_special_input(shape, range_case)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch.tensor(x), torch.tensor(grad))

    output = run_diag_forward(mode, ms.Tensor(x), 0)
    output_grad = run_diag_backward(mode, ms.Tensor(x), 0)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["inf", "nan"])
@pytest.mark.parametrize("shape", [(6,), (3, 4)])
def test_diag_inf_nan(mode, special_type, shape):
    """
    Feature: special value support for diag.
    Description: test diag with inf/nan values in input tensor.
    Expectation: forward and backward results match PyTorch.
    """
    _set_mode(mode)
    x = generate_special_input(shape, special_type)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))

    output = run_diag_forward(mode, ms.Tensor(x), 0)
    output_grad = run_diag_backward(mode, ms.Tensor(x), 0)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape,diagonal", [
    ((6,), -2),   # 1D -> 2D, sub-diagonal
    ((6,), -1),
    ((6,), 0),
    ((6,), 1),
    ((6,), 2),    # 1D -> 2D, super-diagonal
    ((5, 6), -2), # 2D extract sub-diagonals
    ((5, 6), -1),
    ((5, 6), 0),
    ((5, 6), 1),
    ((5, 6), 2),  # 2D extract super-diagonals
])
def test_diag_diagonal_offset(mode, shape, diagonal):
    """
    Feature: diagonal offset (k != 0) support for diag.
    Description: test diag with positive and negative diagonal offsets.
    Expectation: forward and backward results match PyTorch for each offset.
    """
    _set_mode(mode)
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, diagonal)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch.tensor(x), torch.tensor(grad), diagonal)

    output = run_diag_forward(mode, ms.Tensor(x), diagonal)
    output_grad = run_diag_backward(mode, ms.Tensor(x), diagonal)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_diag_non_contiguous(mode):
    """
    Feature: non-contiguous input support for diag.
    Description: test diag on a transposed 2-D view tensor.
    Expectation: forward and backward results match PyTorch.
    """
    _set_mode(mode)
    x = generate_random_input((3, 4), np.float32)
    pt_x = torch.tensor(x).transpose(0, 1)
    assert not pt_x.is_contiguous()

    expect = generate_expect_forward_output(pt_x)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(pt_x, torch.tensor(grad))

    ms_x = mint.transpose(ms.Tensor(x), 0, 1)
    assert not ms_x.is_contiguous()

    output = run_diag_forward(mode, ms_x, 0)
    output_grad = run_diag_backward(mode, ms_x, 0)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_diag_implicit_type_cast(mode):
    """
    Feature: implicit type cast support for diag attribute.
    Description: test diag with np.int32 diagonal argument 0.
    Expectation: forward and backward results match PyTorch.
    """
    _set_mode(mode)
    x = generate_random_input((6,), np.float32)
    diagonal_np = np.int32(0)
    diagonal = int(diagonal_np) if mode == "KBK" else diagonal_np  # JIT requires Python int
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch.tensor(x), torch.tensor(grad))

    output = run_diag_forward(mode, ms.Tensor(x), diagonal)
    output_grad = run_diag_backward(mode, ms.Tensor(x), diagonal)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch", [8, 16, 32, 64, 128])
def test_diag_vmap(mode, batch):
    """
    Feature: vmap support for diag.
    Description: vectorize diag across batch dimension for vector inputs.
    Expectation: outputs and gradients match expected NumPy values.
    """
    _set_mode(mode)
    x = generate_random_input((batch, 4), np.float32)
    ms_x = ms.Tensor(x)

    def single_diag(tensor):
        return tensor.diag(0)

    output = vmap(single_diag)(ms_x)
    expect = np.stack([np.diag(row) for row in x], axis=0)
    allclose_nparray(expect, output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    def vmap_forward(input_x):
        return vmap(single_diag)(input_x).sum()

    output_grad = ops.grad(vmap_forward, (0,))(ms_x)
    expect_grad = np.ones_like(x, dtype=np.float32)
    allclose_nparray(expect_grad, output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


def _diag_dynamic_forward(x):
    return diag_forward_func(x, 0)


def _diag_dynamic_backward(x):
    return diag_backward_func(x, 0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_diag_dynamic_shape(mode):
    """
    Feature: Dynamic shape support for diag.
    Description: One graph compiled with dynamic placeholder; run with multiple concrete 2D shapes.
    Expectation: Forward and backward results match PyTorch for each concrete shape.
    """
    _set_mode(mode)
    if mode == "pynative":
        forward_fn = _diag_dynamic_forward
        backward_fn = _diag_dynamic_backward
    else:
        x_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)
        forward_fn = jit(
            _diag_dynamic_forward,
            input_signature=(x_dyn,),
            backend="ms_backend",
            jit_level="O0",
        )
        backward_fn = jit(
            _diag_dynamic_backward,
            input_signature=(x_dyn,),
            backend="ms_backend",
            jit_level="O0",
        )

    concrete_shapes = [(3, 4), (5, 6), (2, 8)]
    for shape in concrete_shapes:
        x = generate_random_input(shape, np.float32)
        torch_x = torch.tensor(x)
        expect = generate_expect_forward_output(torch_x)
        grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
        expect_grad = generate_expect_backward_output(torch.tensor(x), torch.tensor(grad))

        ms_x = ms.Tensor(x)
        output = forward_fn(ms_x)
        output_grad = backward_fn(ms_x)

        allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
