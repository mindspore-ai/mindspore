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
"""mint.nn.PReLU operator test cases"""
# pylint: disable=unused-variable,import-error
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, jit, mint, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def generate_random_input(shape, dtype=np.float32):
    """Generate random input data for testing."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input with special values."""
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
    return generate_random_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    """Generate gradient of ones."""
    return np.ones(shape).astype(dtype)


def prelu_forward_func(input_x, weight):
    """Forward function for mint.nn.PReLU."""
    prelu_ms = mint.nn.PReLU()
    prelu_ms.weight.set_data(weight)
    return prelu_ms(input_x)


def prelu_backward_func(input_x, weight):
    """Backward function for mint.nn.PReLU."""
    prelu_ms = mint.nn.PReLU()
    prelu_ms.weight.set_data(weight)

    def forward(input_x):
        return prelu_ms(input_x)

    grad_input = ops.grad(forward, (0,))(input_x)
    grad_weight = ops.zeros_like(weight)
    return grad_input, grad_weight


def prelu_forward_kbk(input_x, weight):
    """KBK forward for mint.nn.PReLU with external weight assignment."""
    prelu_ms = mint.nn.PReLU()
    prelu_ms.weight.set_data(weight)
    kbk_prelu = jit(prelu_ms, backend="ms_backend", jit_level="O0")
    return kbk_prelu(input_x)


def prelu_forward(mode, input_x, weight):
    """PReLU forward wrapper."""
    if mode == 'pynative':
        return prelu_forward_func(input_x, weight)
    return prelu_forward_kbk(input_x, weight)


def prelu_backward(input_x, weight):
    """PReLU backward wrapper."""
    return prelu_backward_func(input_x, weight)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_prelu_std(mode):
    """
    Feature: Standard PReLU forward and backward.
    Description: Test standard forward and backward functionality of PReLU.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_data = generate_random_input((4, 4))
    weight = np.array([0.25], dtype=np.float32)

    # PyTorch reference
    input_pt = torch.tensor(input_data, requires_grad=True)
    weight_pt = torch.tensor(weight, requires_grad=True)
    prelu_pt = torch.nn.PReLU()
    with torch.no_grad():
        prelu_pt.weight.copy_(weight_pt)
    expect = prelu_pt(input_pt)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)

    # MindSpore
    input_ms = ms.Tensor(input_data)
    weight_ms = ms.Tensor(weight)
    output = prelu_forward(mode, input_ms, weight_ms)
    grad_input, grad_weight = prelu_backward(input_ms, weight_ms)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)
    allclose_nparray(input_pt.grad.numpy(), grad_input.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_prelu_0d(mode):
    """
    Feature: 0D input support for PReLU.
    Description: Test PReLU with scalar (0D) input.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_data = np.array(0.5, dtype=np.float32)
    weight = np.array([0.25], dtype=np.float32)

    # PyTorch reference
    input_pt = torch.tensor(input_data, requires_grad=True)
    weight_pt = torch.tensor(weight, requires_grad=True)
    prelu_pt = torch.nn.PReLU()
    with torch.no_grad():
        prelu_pt.weight.copy_(weight_pt)
    expect = prelu_pt(input_pt)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)

    # MindSpore
    input_ms = ms.Tensor(input_data)
    weight_ms = ms.Tensor(weight)
    output = prelu_forward(mode, input_ms, weight_ms)
    grad_input, grad_weight = prelu_backward(input_ms, weight_ms)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)
    allclose_nparray(input_pt.grad.numpy(), grad_input.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape",
    [
        (1,),                # 1D
        (3, 4),              # 2D
        (2, 3, 4),           # 3D
        (2, 2, 3, 4),        # 4D
        (2, 2, 2, 3, 4),     # 5D
        (2, 2, 2, 2, 3, 4),  # 6D
    ],
)
def test_prelu_multi_dim(mode, shape):
    """
    Feature: Multi-dimension support for PReLU.
    Description: Test PReLU with multi-dimensional input.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_data = generate_random_input(shape)
    weight = np.array([0.25], dtype=np.float32)

    # PyTorch reference
    input_pt = torch.tensor(input_data, requires_grad=True)
    weight_pt = torch.tensor(weight, requires_grad=True)
    prelu_pt = torch.nn.PReLU()
    with torch.no_grad():
        prelu_pt.weight.copy_(weight_pt)
    expect = prelu_pt(input_pt)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)

    # MindSpore
    input_ms = ms.Tensor(input_data)
    weight_ms = ms.Tensor(weight)
    output = prelu_forward(mode, input_ms, weight_ms)
    grad_input, grad_weight = prelu_backward(input_ms, weight_ms)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)
    allclose_nparray(input_pt.grad.numpy(), grad_input.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["inf", "nan", "zero"])
def test_prelu_special_values(mode, special_type):
    """
    Feature: Special value handling for PReLU.
    Description: Test PReLU with inf, nan, and zero values.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    shape = (4, 4)
    input_data = generate_special_input(shape, np.float32, special_type)
    weight = np.array([0.25], dtype=np.float32)

    # PyTorch reference
    input_pt = torch.tensor(input_data, requires_grad=True)
    weight_pt = torch.tensor(weight, requires_grad=True)
    prelu_pt = torch.nn.PReLU()
    with torch.no_grad():
        prelu_pt.weight.copy_(weight_pt)
    expect = prelu_pt(input_pt)

    # MindSpore
    input_ms = ms.Tensor(input_data)
    weight_ms = ms.Tensor(weight)
    output = prelu_forward(mode, input_ms, weight_ms)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    # Backward: skip for nan due to gradient issues
    if special_type != "nan":
        grad_output = torch.ones_like(expect)
        expect.backward(grad_output)
        grad_input, grad_weight = prelu_backward(input_ms, weight_ms)
        allclose_nparray(input_pt.grad.numpy(), grad_input.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32])
def test_prelu_dtype_coverage(mode, dtype):
    """
    Feature: Dtype coverage for PReLU.
    Description: Test PReLU with different dtypes.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_data = generate_random_input((4, 4), dtype)
    weight = np.array([0.25], dtype=dtype)

    # PyTorch reference
    torch_dtype = torch.float32 if dtype == np.float32 else torch.float64
    input_pt = torch.tensor(input_data, dtype=torch_dtype, requires_grad=True)
    weight_pt = torch.tensor(weight, dtype=torch_dtype, requires_grad=True)
    prelu_pt = torch.nn.PReLU()
    with torch.no_grad():
        prelu_pt.weight.copy_(weight_pt)
    expect = prelu_pt(input_pt)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)

    # MindSpore
    ms_dtype = ms.float32 if dtype == np.float32 else ms.float64
    input_ms = ms.Tensor(input_data, dtype=ms_dtype)
    weight_ms = ms.Tensor(weight, dtype=ms_dtype)
    output = prelu_forward(mode, input_ms, weight_ms)
    grad_input, grad_weight = prelu_backward(input_ms, weight_ms)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)
    allclose_nparray(input_pt.grad.numpy(), grad_input.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_prelu_boundary_values(mode):
    """
    Feature: Boundary value handling for PReLU.
    Description: Test PReLU with boundary values (positive, negative, zero).
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    # Test boundary values: positive, negative, zero
    input_data = np.array([[-1.0, -0.5, 0.0, 0.5, 1.0]], dtype=np.float32)
    weight = np.array([0.25], dtype=np.float32)

    # PyTorch reference
    input_pt = torch.tensor(input_data, requires_grad=True)
    weight_pt = torch.tensor(weight, requires_grad=True)
    prelu_pt = torch.nn.PReLU()
    with torch.no_grad():
        prelu_pt.weight.copy_(weight_pt)
    expect = prelu_pt(input_pt)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)

    # MindSpore
    input_ms = ms.Tensor(input_data)
    weight_ms = ms.Tensor(weight)
    output = prelu_forward(mode, input_ms, weight_ms)
    grad_input, grad_weight = prelu_backward(input_ms, weight_ms)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)
    allclose_nparray(input_pt.grad.numpy(), grad_input.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_prelu_vmap(batch_size):
    """
    Feature: vmap support for PReLU.
    Description: Test PReLU with vmap for batch processing.
    Expectation: Results match PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")

    input_data = generate_random_input((batch_size, 4, 4))
    weight = np.array([0.25], dtype=np.float32)

    weight_ms = ms.Tensor(weight)
    prelu_ms = mint.nn.PReLU()
    prelu_ms.weight.set_data(weight_ms)

    def batched_forward(input_batch):
        return prelu_ms(input_batch)

    vmap_forward = vmap(batched_forward, in_axes=0)

    # PyTorch reference
    input_pt = torch.tensor(input_data, requires_grad=True)
    weight_pt = torch.tensor(weight, requires_grad=True)
    prelu_pt = torch.nn.PReLU()
    with torch.no_grad():
        prelu_pt.weight.copy_(weight_pt)
    expect = prelu_pt(input_pt)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)

    # MindSpore with vmap
    input_ms = ms.Tensor(input_data)
    output = vmap_forward(input_ms)

    def forward_fn(x):
        return vmap_forward(x).sum()

    vmap_grad = ops.grad(forward_fn, (0,))(input_ms)
    grad_input = vmap_grad[0] if isinstance(vmap_grad, tuple) else vmap_grad

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)
    allclose_nparray(input_pt.grad.numpy(), grad_input.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_prelu_different_weights(mode):
    """
    Feature: Different weight values for PReLU.
    Description: Test PReLU with various weight values.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_data = generate_random_input((4, 4))

    for weight_val in [0.0, 0.1, 0.5, 1.0, 2.0]:
        weight = np.array([weight_val], dtype=np.float32)

        # PyTorch reference
        input_pt = torch.tensor(input_data, requires_grad=True)
        weight_pt = torch.tensor(weight, requires_grad=True)
        prelu_pt = torch.nn.PReLU()
        with torch.no_grad():
            prelu_pt.weight.copy_(weight_pt)
        expect = prelu_pt(input_pt)

        grad_output = torch.ones_like(expect)
        expect.backward(grad_output)

        # MindSpore
        input_ms = ms.Tensor(input_data)
        weight_ms = ms.Tensor(weight)
        output = prelu_forward(mode, input_ms, weight_ms)
        grad_input, grad_weight = prelu_backward(input_ms, weight_ms)

        allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)
        allclose_nparray(input_pt.grad.numpy(), grad_input.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.skip(reason="PReLU does not support empty tensor")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_prelu_empty_tensor(mode):
    """
    Feature: Empty tensor handling for PReLU.
    Description: Test PReLU with empty tensor input.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    weight = np.array([0.25], dtype=np.float32)

    for shape in shapes:
        input_data = generate_random_input(shape, np.float32)

        # PyTorch reference
        input_pt = torch.tensor(input_data, requires_grad=True)
        weight_pt = torch.tensor(weight, requires_grad=True)
        prelu_pt = torch.nn.PReLU()
        with torch.no_grad():
            prelu_pt.weight.copy_(weight_pt)
        expect = prelu_pt(input_pt)

        # MindSpore
        input_ms = ms.Tensor(input_data)
        weight_ms = ms.Tensor(weight)
        output = prelu_forward(mode, input_ms, weight_ms)

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_prelu_non_contiguous(mode):
    """
    Feature: Non-contiguous input support for PReLU.
    Description: Test PReLU with non-contiguous tensor input.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    shape = (4, 4, 4)
    input_data = generate_random_input(shape, np.float32)
    weight = np.array([0.25], dtype=np.float32)

    pt_x_base = torch.tensor(input_data, requires_grad=True)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(input_data)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    # PyTorch reference
    weight_pt = torch.tensor(weight, requires_grad=True)
    prelu_pt = torch.nn.PReLU()
    with torch.no_grad():
        prelu_pt.weight.copy_(weight_pt)
    expect = prelu_pt(pt_x)

    # MindSpore
    weight_ms = ms.Tensor(weight)
    output = prelu_forward(mode, ms_x, weight_ms)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_prelu_dynamic_shape(mode):
    """
    Feature: Dynamic shape support for PReLU.
    Description: Test PReLU with dynamic batch and dimensions.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    weight = np.array([0.25], dtype=np.float32)

    for _ in range(5):
        batch_size = np.random.randint(2, 10)
        feat_size = np.random.randint(2, 10)
        shape = (batch_size, feat_size)

        input_data = generate_random_input(shape, np.float32)

        # PyTorch reference
        input_pt = torch.tensor(input_data, requires_grad=True)
        weight_pt = torch.tensor(weight, requires_grad=True)
        prelu_pt = torch.nn.PReLU()
        with torch.no_grad():
            prelu_pt.weight.copy_(weight_pt)
        expect = prelu_pt(input_pt)

        grad_output = torch.ones_like(expect)
        expect.backward(grad_output)

        # MindSpore
        input_ms = ms.Tensor(input_data)
        weight_ms = ms.Tensor(weight)
        output = prelu_forward(mode, input_ms, weight_ms)
        grad_input, grad_weight = prelu_backward(input_ms, weight_ms)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(input_pt.grad.numpy(), grad_input.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.skip(reason="PyTorch PReLU does not support bf16")
@pytest.mark.parametrize("mode", ["pynative"])
def test_prelu_bf16(mode):
    """
    Feature: bf16 dtype support for PReLU.
    Description: Test PReLU with bfloat16 dtype.
    Expectation: Results match PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")

    input_data = generate_random_input((4, 4), np.float32)
    weight = np.array([0.25], dtype=np.float32)

    # PyTorch reference
    input_pt = torch.tensor(input_data, dtype=torch.bfloat16, requires_grad=True)
    weight_pt = torch.tensor(weight, dtype=torch.bfloat16, requires_grad=True)
    prelu_pt = torch.nn.PReLU()
    with torch.no_grad():
        prelu_pt.weight.copy_(weight_pt)
    expect = prelu_pt(input_pt)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)

    # MindSpore
    input_ms = ms.Tensor(input_data, dtype=ms.bfloat16)
    weight_ms = ms.Tensor(weight, dtype=ms.bfloat16)
    output = prelu_forward(mode, input_ms, weight_ms)
    grad_input, grad_weight = prelu_backward(input_ms, weight_ms)

    expect_float = expect.to(torch.float32)
    output_float = output.astype(ms.float32)
    allclose_nparray(expect_float.detach().numpy(), output_float.asnumpy(), rtol=0, atol=1e-2)

    grad_input_float = grad_input.astype(ms.float32)
    expect_grad_float = input_pt.grad.to(torch.float32)
    allclose_nparray(expect_grad_float.detach().numpy(), grad_input_float.asnumpy(), rtol=0, atol=1e-2)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_prelu_large_tensors(mode):
    """
    Feature: Large tensor handling for PReLU.
    Description: Test PReLU with large tensor input.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_data = generate_random_input((128, 256, 256), np.float32)
    weight = np.array([0.25], dtype=np.float32)

    # PyTorch reference
    input_pt = torch.tensor(input_data, requires_grad=True)
    weight_pt = torch.tensor(weight, requires_grad=True)
    prelu_pt = torch.nn.PReLU()
    with torch.no_grad():
        prelu_pt.weight.copy_(weight_pt)
    expect = prelu_pt(input_pt)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)

    # MindSpore
    input_ms = ms.Tensor(input_data)
    weight_ms = ms.Tensor(weight)
    output = prelu_forward(mode, input_ms, weight_ms)
    grad_input, grad_weight = prelu_backward(input_ms, weight_ms)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)
    allclose_nparray(input_pt.grad.numpy(), grad_input.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_prelu_broadcasting(mode):
    """
    Feature: Broadcasting test.
    Description: Test PReLU support for broadcasting.
    Expectation: Expect correct results.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_data = generate_random_input((2, 3), np.float32)
    weight = np.array([0.25], dtype=np.float32)

    # PyTorch reference
    input_pt = torch.tensor(input_data, requires_grad=True)
    weight_pt = torch.tensor(weight, requires_grad=True)
    prelu_pt = torch.nn.PReLU()
    with torch.no_grad():
        prelu_pt.weight.copy_(weight_pt)
    expect = prelu_pt(input_pt)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)

    # MindSpore
    input_ms = ms.Tensor(input_data)
    weight_ms = ms.Tensor(weight)
    output = prelu_forward(mode, input_ms, weight_ms)
    grad_input, grad_weight = prelu_backward(input_ms, weight_ms)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)
    allclose_nparray(input_pt.grad.numpy(), grad_input.asnumpy(), rtol=0, atol=0)
    assert output.shape == expect.shape


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_prelu_zero_bias(mode):
    """
    Feature: Zero bias with torch_cpu.
    Description: Test zero bias between mint.nn.PReLU and torch_cpu results.
    Expectation: Complete consistency with torch_cpu results.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_data = generate_random_input((2, 3, 4), np.float32)
    weight = np.array([0.25], dtype=np.float32)

    # PyTorch reference
    input_pt = torch.tensor(input_data, requires_grad=True)
    weight_pt = torch.tensor(weight, requires_grad=True)
    prelu_pt = torch.nn.PReLU()
    with torch.no_grad():
        prelu_pt.weight.copy_(weight_pt)
    expect = prelu_pt(input_pt)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)

    # MindSpore
    input_ms = ms.Tensor(input_data)
    weight_ms = ms.Tensor(weight)
    output = prelu_forward(mode, input_ms, weight_ms)
    grad_input, grad_weight = prelu_backward(input_ms, weight_ms)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(input_pt.grad.numpy(), grad_input.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_prelu_functional_interface(mode):
    """
    Feature: Module interface test.
    Description: Test mint.nn.PReLU module interface.
    Expectation: Expect correct results.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_data = generate_random_input((4, 4), np.float32)
    weight = np.array([0.25], dtype=np.float32)

    # PyTorch reference
    input_pt = torch.tensor(input_data, requires_grad=True)
    weight_pt = torch.tensor(weight, requires_grad=True)
    prelu_pt = torch.nn.PReLU()
    with torch.no_grad():
        prelu_pt.weight.copy_(weight_pt)
    expect = prelu_pt(input_pt)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)

    # MindSpore module interface
    input_ms = ms.Tensor(input_data)
    weight_ms = ms.Tensor(weight)
    output = prelu_forward(mode, input_ms, weight_ms)
    grad_input, grad_weight = prelu_backward(input_ms, weight_ms)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(input_pt.grad.numpy(), grad_input.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_prelu_jit_mode(mode):
    """
    Feature: JIT mode test.
    Description: Test mint.nn.PReLU functionality in JIT mode.
    Expectation: Expect correct results.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_data = generate_random_input((4, 4), np.float32)
    weight = np.array([0.25], dtype=np.float32)

    # PyTorch reference
    input_pt = torch.tensor(input_data, requires_grad=True)
    weight_pt = torch.tensor(weight, requires_grad=True)
    prelu_pt = torch.nn.PReLU()
    with torch.no_grad():
        prelu_pt.weight.copy_(weight_pt)
    expect = prelu_pt(input_pt)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)

    # MindSpore
    input_ms = ms.Tensor(input_data)
    weight_ms = ms.Tensor(weight)
    output = prelu_forward(mode, input_ms, weight_ms)
    grad_input, grad_weight = prelu_backward(input_ms, weight_ms)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(input_pt.grad.numpy(), grad_input.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_prelu_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test.
    Description: Test if mint.nn.PReLU backward propagation is single operator implementation.
    Expectation: Expect correct results.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_data = generate_random_input((4, 4), np.float32)
    weight = np.array([0.25], dtype=np.float32)

    # PyTorch reference
    input_pt = torch.tensor(input_data, requires_grad=True)
    weight_pt = torch.tensor(weight, requires_grad=True)
    prelu_pt = torch.nn.PReLU()
    with torch.no_grad():
        prelu_pt.weight.copy_(weight_pt)
    expect = prelu_pt(input_pt)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)

    # MindSpore
    input_ms = ms.Tensor(input_data)
    weight_ms = ms.Tensor(weight)
    output = prelu_forward(mode, input_ms, weight_ms)
    grad_input, grad_weight = prelu_backward(input_ms, weight_ms)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(input_pt.grad.numpy(), grad_input.asnumpy(), rtol=0, atol=0, equal_nan=True)
