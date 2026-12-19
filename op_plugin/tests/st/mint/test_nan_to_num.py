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
"""nan_to_num op test case"""
# pylint: disable=not-callable

import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import jit, mint, ops, vmap

from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate random input data for testing."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_input_with_nan(shape, dtype):
    """Generate input with NaN values."""
    x = generate_random_input(shape, dtype)
    x.reshape(-1)[0] = np.nan
    return x


def generate_input_with_inf(shape, dtype):
    """Generate input with inf values."""
    x = generate_random_input(shape, dtype)
    flat = x.reshape(-1)
    flat[0] = np.inf
    if flat.size > 1:
        flat[1] = -np.inf
    return x


def generate_input_with_special(shape, dtype):
    """Generate input with nan, posinf and neginf."""
    x = generate_random_input(shape, dtype)
    flat = x.reshape(-1)
    flat[0] = np.nan
    if flat.size > 1:
        flat[1] = np.inf
    if flat.size > 2:
        flat[2] = -np.inf
    return x


def generate_expect_forward_output(x, nan=0.0, posinf=None, neginf=None):
    """Generate expected forward output using PyTorch."""
    return torch.nan_to_num(torch.tensor(x), nan=nan, posinf=posinf, neginf=neginf)


def generate_expect_backward_output(x, nan=0.0, posinf=None, neginf=None):
    """Generate expected backward output using PyTorch."""
    x_pt = torch.tensor(x, requires_grad=True)
    out = torch.nan_to_num(x_pt, nan=nan, posinf=posinf, neginf=neginf)
    out.backward(torch.ones_like(out))
    return x_pt.grad


def nan_to_num_forward_func(x, nan=0.0, posinf=None, neginf=None):
    """MindSpore nan_to_num forward function."""
    return mint.nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf)


def nan_to_num_backward_func(x, nan=0.0, posinf=None, neginf=None):
    """MindSpore nan_to_num backward function."""

    def forward_fn(input_x):
        return mint.nan_to_num(input_x, nan=nan, posinf=posinf, neginf=neginf)

    return ops.grad(forward_fn, (0,))(x)


KBK_NAN_TO_NUM_FORWARD = jit(nan_to_num_forward_func, backend="ms_backend", jit_level="O0")
KBK_NAN_TO_NUM_BACKWARD = jit(nan_to_num_backward_func, backend="ms_backend", jit_level="O0")


def nan_to_num_forward(mode, x, nan=0.0, posinf=None, neginf=None):
    """Operator forward wrapper."""
    if mode == "pynative":
        return nan_to_num_forward_func(x, nan=nan, posinf=posinf, neginf=neginf)
    return KBK_NAN_TO_NUM_FORWARD(x, nan=nan, posinf=posinf, neginf=neginf)


def nan_to_num_backward(mode, x, nan=0.0, posinf=None, neginf=None):
    """Operator backward wrapper."""
    if mode == "pynative":
        return nan_to_num_backward_func(x, nan=nan, posinf=posinf, neginf=neginf)
    return KBK_NAN_TO_NUM_BACKWARD(x, nan=nan, posinf=posinf, neginf=neginf)


def set_mode(mode):
    """Set execution mode."""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def compare_forward_backward(mode, x_np, nan=0.0, posinf=None, neginf=None):
    """Compare forward/backward results with PyTorch."""
    ms_x = ms.Tensor(x_np)
    ms_out = nan_to_num_forward(mode, ms_x, nan=nan, posinf=posinf, neginf=neginf)
    ms_grad = nan_to_num_backward(mode, ms_x, nan=nan, posinf=posinf, neginf=neginf)

    pt_out = generate_expect_forward_output(x_np, nan=nan, posinf=posinf, neginf=neginf)
    pt_grad = generate_expect_backward_output(x_np, nan=nan, posinf=posinf, neginf=neginf)

    allclose_nparray(ms_out.asnumpy(), pt_out.detach().numpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(ms_grad.asnumpy(), pt_grad.detach().numpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nan_to_num_basic(mode):
    """
    Feature: Basic functionality of nan_to_num.
    Description: Verify forward and backward results with mixed nan, +inf and -inf input in pynative and KBK modes.
    Expectation: Forward and backward outputs are identical to PyTorch.
    """
    set_mode(mode)
    x = generate_input_with_special((3, 4), np.float32)
    compare_forward_backward(mode, x)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nan_to_num_custom_values(mode):
    """
    Feature: Custom replacement values of nan_to_num.
    Description: Verify forward and backward with explicit nan, posinf and neginf
        replacement values in pynative and KBK modes.
    Expectation: Forward and backward outputs are identical to PyTorch.
    """
    set_mode(mode)
    x = generate_input_with_special((3, 4), np.float32)
    compare_forward_backward(mode, x, nan=1.0, posinf=100.0, neginf=-100.0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nan_to_num_nan_only(mode):
    """
    Feature: NaN-only replacement behavior.
    Description: Verify forward and backward when only nan values exist in input and nan replacement is applied.
    Expectation: Forward and backward outputs are identical to PyTorch.
    """
    set_mode(mode)
    x = generate_input_with_nan((3, 4), np.float32)
    compare_forward_backward(mode, x, nan=0.0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nan_to_num_posinf_only(mode):
    """
    Feature: Positive infinity replacement behavior.
    Description: Verify forward and backward when +inf and -inf values exist and only posinf replacement is configured.
    Expectation: Forward and backward outputs are identical to PyTorch.
    """
    set_mode(mode)
    x = generate_input_with_inf((3, 4), np.float32)
    compare_forward_backward(mode, x, posinf=100.0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nan_to_num_neginf_only(mode):
    """
    Feature: Negative infinity replacement behavior.
    Description: Verify forward and backward when +inf and -inf values exist and only neginf replacement is configured.
    Expectation: Forward and backward outputs are identical to PyTorch.
    """
    set_mode(mode)
    x = generate_input_with_inf((3, 4), np.float32)
    compare_forward_backward(mode, x, neginf=-100.0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32])
def test_nan_to_num_dtype_coverage(mode, dtype):
    """
    Feature: Dtype coverage for nan_to_num.
    Description: Verify forward and backward for supported floating dtype in pynative and KBK modes.
    Expectation: Forward and backward outputs are identical to PyTorch.
    """
    set_mode(mode)
    x = generate_input_with_special((3, 4), dtype)
    compare_forward_backward(mode, x)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape",
    [
        (),
        (4,),
        (3, 4),
        (2, 3, 4),
        (2, 2, 3, 4),
        (2, 2, 2, 3, 4),
        (2, 2, 2, 2, 3, 4),
        (2, 2, 2, 2, 2, 3, 4),
        (2, 2, 2, 2, 2, 2, 3, 4),
    ],
)
def test_nan_to_num_dimensions_0d_to_8d(mode, shape):
    """
    Feature: Dimension coverage from 0D to 8D.
    Description: Verify forward and backward on scalar and tensors from rank 1 to rank 8 in pynative and KBK modes.
    Expectation: Forward and backward outputs are identical to PyTorch.
    """
    set_mode(mode)
    x = generate_input_with_special(shape, np.float32) if shape != () else np.array(np.nan, dtype=np.float32)
    compare_forward_backward(mode, x)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nan_to_num_no_special_values(mode):
    """
    Feature: Input without special values.
    Description: Verify forward and backward when input contains no nan or infinity values in pynative and KBK modes.
    Expectation: Forward and backward outputs are identical to PyTorch.
    """
    set_mode(mode)
    x = generate_random_input((3, 4), np.float32)
    compare_forward_backward(mode, x)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nan_to_num_empty_tensor(mode):
    """
    Feature: Empty tensor handling.
    Description: Verify nan_to_num output shape and values for empty tensor input in pynative and KBK modes.
    Expectation: Output shape and values are identical to PyTorch.
    """
    set_mode(mode)
    x = np.zeros((4, 0), dtype=np.float32)
    ms_out = nan_to_num_forward(mode, ms.Tensor(x))
    pt_out = generate_expect_forward_output(x)
    assert ms_out.shape == pt_out.shape
    allclose_nparray(ms_out.asnumpy(), pt_out.detach().numpy(), rtol=0, atol=0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nan_to_num_non_contiguous(mode):
    """
    Feature: Non-contiguous input support.
    Description: Verify forward and backward on transposed non-contiguous tensors in pynative and KBK modes.
    Expectation: Forward and backward outputs are identical to PyTorch.
    """
    set_mode(mode)

    x_base = np.ones((2, 10), dtype=np.float32)

    pt_x = torch.tensor(x_base).transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x = mint.transpose(ms.Tensor(x_base), 0, 1)
    assert not ms_x.is_contiguous()

    ms_out = nan_to_num_forward(mode, ms_x)
    ms_grad = nan_to_num_backward(mode, ms_x)

    pt_ref = pt_x.detach().numpy()
    pt_out = generate_expect_forward_output(pt_ref)
    pt_grad = generate_expect_backward_output(pt_ref)

    allclose_nparray(ms_out.asnumpy(), pt_out.detach().numpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(ms_grad.asnumpy(), pt_grad.detach().numpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nan_to_num_large_tensor(mode):
    """
    Feature: Large tensor coverage.
    Description: Verify forward and backward on large input tensors in pynative and KBK modes.
    Expectation: Forward and backward outputs are identical to PyTorch.
    """
    set_mode(mode)
    x = generate_input_with_special((1000, 500), np.float32)
    compare_forward_backward(mode, x)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nan_to_num_precision_float32(mode):
    """
    Feature: Float32 precision check.
    Description: Verify forward and backward numerical precision on float32 inputs in pynative and KBK modes.
    Expectation: Forward and backward outputs are identical to PyTorch.
    """
    set_mode(mode)
    x = generate_input_with_special((10, 20), np.float32)
    compare_forward_backward(mode, x)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nan_to_num_zero_replacement(mode):
    """
    Feature: Zero replacement values.
    Description: Verify forward and backward when nan, posinf and neginf
        replacement values are all zeros in pynative and KBK modes.
    Expectation: Forward and backward outputs are identical to PyTorch.
    """
    set_mode(mode)
    x = generate_input_with_special((3, 4), np.float32)
    compare_forward_backward(mode, x, nan=0.0, posinf=0.0, neginf=0.0)


@pytest.mark.skip(reason="bf16 not supported for nan_to_num in current MindSpore version")
@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_nan_to_num_bf16(mode):
    """
    Feature: BF16 coverage.
    Description: Verify nan_to_num forward behavior on bf16 input in pynative mode.
    Expectation: Forward output is identical to PyTorch bf16 reference.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x = generate_input_with_special((4, 4), np.float32)
    ms_x = ms.Tensor(x, dtype=ms.bfloat16)
    pt_x = torch.tensor(x, dtype=torch.bfloat16)

    output = nan_to_num_forward_func(ms_x)
    expected = torch.nan_to_num(pt_x)

    allclose_nparray(output.float().asnumpy(), expected.float().detach().numpy(), rtol=0, atol=0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_nan_to_num_vmap(mode, batch_size):
    """
    Feature: Vmap support for nan_to_num.
    Description: Verify vmap forward and backward results across multiple batch sizes in pynative mode.
    Expectation: Forward and backward outputs are identical to PyTorch.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x = generate_input_with_special((batch_size, 4, 4), np.float32)

    def one_forward(input_x):
        return nan_to_num_forward_func(input_x)

    vmap_forward = vmap(one_forward, in_axes=0)
    ms_out = vmap_forward(ms.Tensor(x))

    pt_out = torch.nan_to_num(torch.tensor(x))
    allclose_nparray(ms_out.asnumpy(), pt_out.detach().numpy(), rtol=0, atol=0, equal_nan=True)

    def forward_fn(input_x):
        return vmap_forward(input_x).sum()

    ms_grad = ops.grad(forward_fn, (0,))(ms.Tensor(x))
    pt_grad = generate_expect_backward_output(x)
    allclose_nparray(ms_grad.asnumpy(), pt_grad.detach().numpy(), rtol=0, atol=0, equal_nan=True)
