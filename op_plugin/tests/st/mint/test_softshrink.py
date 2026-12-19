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

"""softshrink op test case"""
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import jit, mint, ops, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def set_mode(mode):
    """Set running mode."""
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_random_input(shape, dtype):
    """Generate random input data."""
    return np.random.uniform(-5, 5, shape).astype(dtype)


def generate_special_input(shape, special_type):
    """Generate input with special values."""
    if special_type == "inf":
        input_data = np.ones(shape, dtype=np.float32)
        input_data.flat[0] = np.inf
        input_data.flat[-1] = -np.inf
        return input_data
    if special_type == "nan":
        input_data = np.ones(shape, dtype=np.float32)
        input_data.flat[0] = np.nan
        return input_data
    if special_type == "zero":
        return np.zeros(shape, dtype=np.float32)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(np.float32)
    return np.random.uniform(-1e-9, 1e-9, shape).astype(np.float32)


def softshrink_forward_func(input_data, lambd):
    """Forward function for mint.nn.functional.softshrink."""
    return mint.nn.functional.softshrink(input_data, lambd=lambd)


def softshrink_backward_func(input_data, lambd):
    """Backward function for mint.nn.functional.softshrink."""

    def forward(forward_input):
        return mint.nn.functional.softshrink(forward_input, lambd=lambd)

    return ops.grad(forward, (0,))(input_data)


KBK_SOFTSHRINK_FORWARD = jit(softshrink_forward_func, backend="ms_backend", jit_level="O0")
KBK_SOFTSHRINK_BACKWARD = jit(softshrink_backward_func, backend="ms_backend", jit_level="O0")


def softshrink_forward(mode, input_data, lambd):
    """Forward wrapper for pynative and KBK."""
    if mode == "pynative":
        return softshrink_forward_func(input_data, lambd)
    return KBK_SOFTSHRINK_FORWARD(input_data, lambd)


def softshrink_backward(mode, input_data, lambd):
    """Backward wrapper for pynative and KBK."""
    if mode == "pynative":
        return softshrink_backward_func(input_data, lambd)
    return KBK_SOFTSHRINK_BACKWARD(input_data, lambd)


def check_forward_backward(mode, input_data, lambd, equal_nan=False):
    """Check forward and backward against torch with zero tolerance."""
    set_mode(mode)

    pt_x = torch.from_numpy(input_data).clone().requires_grad_(True)
    pt_out = torch.nn.functional.softshrink(pt_x, lambd=lambd)
    pt_out.backward(torch.ones_like(pt_out))

    ms_out = softshrink_forward(mode, ms.Tensor(input_data), lambd)
    ms_x = ms.Tensor(input_data)
    ms_x.requires_grad = True
    ms_grad = softshrink_backward(mode, ms_x, lambd)

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0, equal_nan=equal_nan)
    allclose_nparray(pt_x.grad.detach().numpy(), ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=equal_nan)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("lambd", [0.0, 0.5, 1.0, 2.0])
def test_softshrink_std(mode, lambd):
    """
    Feature: Standard softshrink behavior.
    Description: Verify forward and backward correctness for common lambd values.
    Expectation: Forward outputs and input gradients match PyTorch exactly.
    """
    check_forward_backward(mode, generate_random_input((4, 4), np.float32), lambd)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_softshrink_dtype_coverage(mode, dtype):
    """
    Feature: Dtype coverage.
    Description: Verify forward and backward on supported floating dtypes.
    Expectation: Forward outputs and input gradients match PyTorch exactly.
    """
    check_forward_backward(mode, generate_random_input((4, 4), dtype), lambd=0.5)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(), (4,), (4, 4), (2, 3, 4), (2, 3, 4, 4), (2, 2, 3, 4, 4)])
def test_softshrink_shapes(mode, shape):
    """
    Feature: Shape coverage.
    Description: Verify forward and backward across 0D-5D shapes.
    Expectation: Forward outputs and input gradients match PyTorch exactly.
    """
    check_forward_backward(mode, generate_random_input(shape, np.float32), lambd=0.5)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_softshrink_zero_lambd(mode):
    """
    Feature: Zero lambd behavior.
    Description: Verify softshrink with lambd=0 behaves as identity in forward and backward.
    Expectation: Forward outputs and input gradients match PyTorch exactly.
    """
    check_forward_backward(mode, generate_random_input((8, 8), np.float32), lambd=0.0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["inf", "zero", "large", "small"])
def test_softshrink_special_values(mode, special_type):
    """
    Feature: Special value handling.
    Description: Verify forward and backward for inf/nan/zero/large/small inputs.
    Expectation: Forward outputs and input gradients match PyTorch exactly.
    """
    check_forward_backward(mode, generate_special_input((4, 4), special_type), lambd=0.5, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_softshrink_empty_tensor(mode):
    """
    Feature: Empty tensor handling.
    Description: Verify forward and backward behavior for empty tensor input.
    Expectation: Forward outputs and input gradients match PyTorch exactly.
    """
    check_forward_backward(mode, np.empty((0,), dtype=np.float32), lambd=0.5)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_softshrink_dynamic_shape_variants(mode):
    """
    Feature: Dynamic shape style coverage.
    Description: Verify one compiled path across multiple input shapes.
    Expectation: Forward outputs and input gradients match PyTorch exactly.
    """
    for shape in [(3, 4), (5, 4), (2, 3, 4), (3, 3, 4)]:
        check_forward_backward(mode, generate_random_input(shape, np.float32), lambd=0.5)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_softshrink_large_tensor(mode):
    """
    Feature: Large tensor coverage.
    Description: Verify forward and backward on large tensor input.
    Expectation: Forward outputs and input gradients match PyTorch exactly.
    """
    check_forward_backward(mode, generate_random_input((32, 64, 64), np.float32), lambd=0.5)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_softshrink_non_contiguous(mode):
    """
    Feature: Non-contiguous input support.
    Description: Verify non-contiguous input behavior for softshrink.
    Expectation: Forward outputs and input gradients match PyTorch exactly.
    """
    set_mode(mode)
    lambd = 0.5
    input_data = generate_random_input((4, 4, 4), np.float32)

    pt_x = torch.from_numpy(input_data).transpose(0, 1).clone().requires_grad_(True)
    pt_out = torch.nn.functional.softshrink(pt_x, lambd=lambd)
    pt_out.backward(torch.ones_like(pt_out))

    ms_x = mint.transpose(ms.Tensor(input_data), 0, 1)
    ms_out = softshrink_forward(mode, ms_x, lambd)
    ms_x_grad = ms.Tensor(ms_x.asnumpy())
    ms_x_grad.requires_grad = True
    ms_grad = softshrink_backward(mode, ms_x_grad, lambd)

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(pt_x.grad.detach().numpy(), ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_softshrink_vmap(mode, batch_size):
    """
    Feature: Vmap support.
    Description: Verify forward and backward with vmap for batch sizes 8/16/32/64/128.
    Expectation: Forward outputs and input gradients match PyTorch exactly.
    """
    set_mode(mode)
    lambd = 0.5
    input_data = generate_random_input((batch_size, 4, 4), np.float32)

    pt_x = torch.from_numpy(input_data).clone().requires_grad_(True)
    pt_out = torch.nn.functional.softshrink(pt_x, lambd=lambd)
    pt_out.backward(torch.ones_like(pt_out))

    def single_forward(x):
        return softshrink_forward(mode, x, lambd)

    ms_x = ms.Tensor(input_data)
    vmap_softshrink = vmap(single_forward, in_axes=0, out_axes=0)
    if mode == "KBK":
        vmap_softshrink = jit(vmap_softshrink, backend="ms_backend", jit_level="O0")
    ms_out = vmap_softshrink(ms_x)
    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)

    def vmap_forward_sum(x):
        return vmap_softshrink(x).sum()

    ms_grad = ops.grad(vmap_forward_sum, (0,))(ms_x)
    allclose_nparray(pt_x.grad.detach().numpy(), ms_grad.asnumpy(), rtol=0, atol=0)
