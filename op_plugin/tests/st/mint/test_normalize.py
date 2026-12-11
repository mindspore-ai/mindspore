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
"""mint.nn.functional.normalize operator test cases"""
# pylint: disable=unused-variable,import-error
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, jit, mint
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def generate_random_input(shape, dtype=np.float32):
    """Generate random input data for testing."""
    return np.random.uniform(0.1, 5.0, shape).astype(dtype)


def normalize_forward_func(input_x, p=2.0, dim=1, eps=1e-12):
    """Forward function for mint.nn.functional.normalize."""
    return mint.nn.functional.normalize(input_x, p=p, dim=dim, eps=eps)


def normalize_backward_func(input_x, p=2.0, dim=1, eps=1e-12):
    """Backward function for mint.nn.functional.normalize."""
    def forward(input_x):
        return mint.nn.functional.normalize(input_x, p=p, dim=dim, eps=eps)
    return ops.grad(forward, (0,))(input_x)


# KBK mode wrappers
KBK_NORMALIZE_FORWARD = jit(normalize_forward_func, backend="ms_backend", jit_level="O0")
KBK_NORMALIZE_BACKWARD = jit(normalize_backward_func, backend="ms_backend", jit_level="O0")


def normalize_forward(mode, input_x, p=2.0, dim=1, eps=1e-12):
    """normalize forward wrapper."""
    if mode == 'pynative':
        return normalize_forward_func(input_x, p, dim, eps)
    return KBK_NORMALIZE_FORWARD(input_x, p, dim, eps)


def normalize_backward(mode, input_x, p=2.0, dim=1, eps=1e-12):
    """normalize backward wrapper."""
    if mode == 'pynative':
        return normalize_backward_func(input_x, p, dim, eps)
    return KBK_NORMALIZE_BACKWARD(input_x, p, dim, eps)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_normalize_std(mode):
    """
    Feature: Standard normalize forward and backward.
    Description: Test standard L2 normalization along dim=1.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_x = generate_random_input((4, 5))

    # PyTorch reference
    torch_input = torch.tensor(input_x, requires_grad=True)
    torch_out = torch.nn.functional.normalize(torch_input, p=2.0, dim=1, eps=1e-12)
    torch_out.backward(torch.ones_like(torch_out))
    torch_grad = torch_input.grad.clone()

    # MindSpore
    ms_input = ms.Tensor(input_x)
    ms_out = normalize_forward(mode, ms_input, p=2.0, dim=1, eps=1e-12)
    ms_grad = normalize_backward(mode, ms_input, p=2.0, dim=1, eps=1e-12)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(torch_grad.numpy(), ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("p", [1.0, 2.0, float('inf')])
def test_normalize_different_p(mode, p):
    """
    Feature: Different p values for normalize.
    Description: Test normalize with different norm orders (L1, L2, L-inf).
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_x = generate_random_input((3, 4))

    # PyTorch reference
    torch_input = torch.tensor(input_x, requires_grad=True)
    torch_out = torch.nn.functional.normalize(torch_input, p=p, dim=1, eps=1e-12)
    torch_out.backward(torch.ones_like(torch_out))
    torch_grad = torch_input.grad.clone()

    # MindSpore
    ms_input = ms.Tensor(input_x)
    ms_out = normalize_forward(mode, ms_input, p=p, dim=1, eps=1e-12)
    ms_grad = normalize_backward(mode, ms_input, p=p, dim=1, eps=1e-12)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(torch_grad.numpy(), ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dim", [0, 1, 2])
def test_normalize_different_dim(mode, dim):
    """
    Feature: Different dim for normalize.
    Description: Test normalize along different dimensions.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_x = generate_random_input((3, 4, 5))

    # PyTorch reference
    torch_input = torch.tensor(input_x, requires_grad=True)
    torch_out = torch.nn.functional.normalize(torch_input, p=2.0, dim=dim, eps=1e-12)
    torch_out.backward(torch.ones_like(torch_out))
    torch_grad = torch_input.grad.clone()

    # MindSpore
    ms_input = ms.Tensor(input_x)
    ms_out = normalize_forward(mode, ms_input, p=2.0, dim=dim, eps=1e-12)
    ms_grad = normalize_backward(mode, ms_input, p=2.0, dim=dim, eps=1e-12)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(torch_grad.numpy(), ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("eps", [1e-12, 1e-8, 1e-4])
def test_normalize_different_eps(mode, eps):
    """
    Feature: Different eps values for normalize.
    Description: Test normalize with different epsilon values.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_x = generate_random_input((3, 4))

    # PyTorch reference
    torch_input = torch.tensor(input_x, requires_grad=True)
    torch_out = torch.nn.functional.normalize(torch_input, p=2.0, dim=1, eps=eps)
    torch_out.backward(torch.ones_like(torch_out))
    torch_grad = torch_input.grad.clone()

    # MindSpore
    ms_input = ms.Tensor(input_x)
    ms_out = normalize_forward(mode, ms_input, p=2.0, dim=1, eps=eps)
    ms_grad = normalize_backward(mode, ms_input, p=2.0, dim=1, eps=eps)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(torch_grad.numpy(), ms_grad.asnumpy(), rtol=0, atol=0)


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
        (2, 3),
        (3, 4, 5),
        (2, 2, 3, 4),
        (1, 10),
    ],
)
def test_normalize_multi_dim(mode, shape):
    """
    Feature: Multi-dimension support for normalize.
    Description: Test normalize with various input shapes.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_x = generate_random_input(shape)

    # PyTorch reference
    torch_input = torch.tensor(input_x, requires_grad=True)
    torch_out = torch.nn.functional.normalize(torch_input, p=2.0, dim=1, eps=1e-12)
    torch_out.backward(torch.ones_like(torch_out))
    torch_grad = torch_input.grad.clone()

    # MindSpore
    ms_input = ms.Tensor(input_x)
    ms_out = normalize_forward(mode, ms_input, p=2.0, dim=1, eps=1e-12)
    ms_grad = normalize_backward(mode, ms_input, p=2.0, dim=1, eps=1e-12)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(torch_grad.numpy(), ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_normalize_non_contiguous(mode):
    """
    Feature: Non-contiguous input support for normalize.
    Description: Test normalize with transposed input.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_x = generate_random_input((3, 5))

    # PyTorch reference: transpose yields non-contiguous view
    torch_input = torch.tensor(input_x).t().contiguous()
    torch_input.requires_grad = True
    torch_out = torch.nn.functional.normalize(torch_input, p=2.0, dim=1, eps=1e-12)
    torch_out.backward(torch.ones_like(torch_out))
    torch_grad = torch_input.grad.clone()

    # MindSpore: mint.transpose yields non-contiguous tensor
    ms_input_base = ms.Tensor(input_x)
    ms_input = mint.transpose(ms_input_base, 0, 1)
    ms_out = normalize_forward(mode, ms_input, p=2.0, dim=1, eps=1e-12)
    ms_grad = normalize_backward(mode, ms_input, p=2.0, dim=1, eps=1e-12)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(torch_grad.numpy(), ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_normalize_boundary_values(mode):
    """
    Feature: Boundary value handling for normalize.
    Description: Test normalize with very small values near eps.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    # Very small values close to eps
    input_x = np.array([[1e-13, 2e-13, 3e-13]], dtype=np.float32)

    # PyTorch reference
    torch_input = torch.tensor(input_x, requires_grad=True)
    torch_out = torch.nn.functional.normalize(torch_input, p=2.0, dim=1, eps=1e-12)
    torch_out.backward(torch.ones_like(torch_out))
    torch_grad = torch_input.grad.clone()

    # MindSpore
    ms_input = ms.Tensor(input_x)
    ms_out = normalize_forward(mode, ms_input, p=2.0, dim=1, eps=1e-12)
    ms_grad = normalize_backward(mode, ms_input, p=2.0, dim=1, eps=1e-12)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(torch_grad.numpy(), ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_normalize_large_tensor(mode):
    """
    Feature: Large tensor handling for normalize.
    Description: Test normalize with large tensor input.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_x = generate_random_input((512, 1024))

    # PyTorch reference
    torch_input = torch.tensor(input_x, requires_grad=True)
    torch_out = torch.nn.functional.normalize(torch_input, p=2.0, dim=1, eps=1e-12)
    torch_out.backward(torch.ones_like(torch_out))
    torch_grad = torch_input.grad.clone()

    # MindSpore
    ms_input = ms.Tensor(input_x)
    ms_out = normalize_forward(mode, ms_input, p=2.0, dim=1, eps=1e-12)
    ms_grad = normalize_backward(mode, ms_input, p=2.0, dim=1, eps=1e-12)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(torch_grad.numpy(), ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.skip(reason="normalize does not support empty tensor")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_normalize_empty_tensor(mode):
    """
    Feature: Empty tensor handling for normalize.
    Description: Test normalize with empty tensor input.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        input_x = generate_random_input(shape)

        ms_input = ms.Tensor(input_x)
        ms_out = normalize_forward(mode, ms_input, p=2.0, dim=1, eps=1e-12)
        assert ms_out.shape == input_x


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_normalize_0d(mode):
    """
    Feature: 0D input support for normalize.
    Description: Test normalize with scalar (0D) input.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_x = np.array(5.0, dtype=np.float32)

    # PyTorch reference
    torch_input = torch.tensor(input_x, requires_grad=True)
    torch_out = torch.nn.functional.normalize(torch_input, p=2.0, dim=0, eps=1e-12)
    torch_out.backward(torch.ones_like(torch_out))
    torch_grad = torch_input.grad.clone()

    # MindSpore
    ms_input = ms.Tensor(input_x)
    ms_out = normalize_forward(mode, ms_input, p=2.0, dim=0, eps=1e-12)
    ms_grad = normalize_backward(mode, ms_input, p=2.0, dim=0, eps=1e-12)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(torch_grad.numpy(), ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_normalize_inf_nan(mode):
    """
    Feature: inf and nan handling for normalize.
    Description: Test normalize with inf and nan values.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_x = np.array([[1.0, np.inf, np.nan, 2.0]], dtype=np.float32)

    # PyTorch reference
    torch_input = torch.tensor(input_x, requires_grad=True)
    torch_out = torch.nn.functional.normalize(torch_input, p=2.0, dim=1, eps=1e-12)
    torch_out.backward(torch.ones_like(torch_out))
    torch_grad = torch_input.grad.clone()

    # MindSpore
    ms_input = ms.Tensor(input_x)
    ms_out = normalize_forward(mode, ms_input, p=2.0, dim=1, eps=1e-12)
    ms_grad = normalize_backward(mode, ms_input, p=2.0, dim=1, eps=1e-12)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(torch_grad.numpy(), ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_normalize_dtype(mode, dtype):
    """
    Feature: Dtype coverage for normalize.
    Description: Test normalize with different dtypes.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_x = generate_random_input((4, 5), dtype)

    # PyTorch reference
    torch_dtype = torch.float32 if dtype == np.float32 else torch.float64
    torch_input = torch.tensor(input_x, dtype=torch_dtype, requires_grad=True)
    torch_out = torch.nn.functional.normalize(torch_input, p=2.0, dim=1, eps=1e-12)
    torch_out.backward(torch.ones_like(torch_out))
    torch_grad = torch_input.grad.clone()

    # MindSpore
    ms_dtype = ms.float32 if dtype == np.float32 else ms.float64
    ms_input = ms.Tensor(input_x, dtype=ms_dtype)
    ms_out = normalize_forward(mode, ms_input, p=2.0, dim=1, eps=1e-12)
    ms_grad = normalize_backward(mode, ms_input, p=2.0, dim=1, eps=1e-12)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(torch_grad.numpy(), ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_normalize_dynamic_shape(mode):
    """
    Feature: Dynamic shape support for normalize.
    Description: Test normalize with dynamic batch and dimensions.
    Expectation: Results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    for _ in range(5):
        batch_size = np.random.randint(2, 10)
        feat_size = np.random.randint(2, 10)
        shape = (batch_size, feat_size)

        input_x = generate_random_input(shape)

        # PyTorch reference
        torch_input = torch.tensor(input_x, requires_grad=True)
        torch_out = torch.nn.functional.normalize(torch_input, p=2.0, dim=1, eps=1e-12)
        torch_out.backward(torch.ones_like(torch_out))
        torch_grad = torch_input.grad.clone()

        # MindSpore
        ms_input = ms.Tensor(input_x)
        ms_out = normalize_forward(mode, ms_input, p=2.0, dim=1, eps=1e-12)
        ms_grad = normalize_backward(mode, ms_input, p=2.0, dim=1, eps=1e-12)

        allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
        allclose_nparray(torch_grad.numpy(), ms_grad.asnumpy(), rtol=0, atol=0)
        assert ms_out.shape == torch_out.shape


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.skip(reason="MindSpore does not support bf16 for normalize")
@pytest.mark.parametrize("mode", ["pynative"])
def test_normalize_bf16(mode):
    """
    Feature: bf16 dtype support for normalize.
    Description: Test normalize with bfloat16 dtype.
    Expectation: Results match PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")

    input_x = generate_random_input((4, 5))

    # PyTorch reference
    torch_input = torch.tensor(input_x, dtype=torch.bfloat16, requires_grad=True)
    torch_out = torch.nn.functional.normalize(torch_input, p=2.0, dim=1, eps=1e-12)
    torch_out.backward(torch.ones_like(torch_out))
    torch_grad = torch_input.grad.clone()

    # MindSpore
    ms_input = ms.Tensor(input_x, dtype=ms.bfloat16)
    ms_out = normalize_forward(mode, ms_input, p=2.0, dim=1, eps=1e-12)
    ms_grad = normalize_backward(mode, ms_input, p=2.0, dim=1, eps=1e-12)

    torch_out_float = torch_out.to(torch.float32)
    ms_out_float = ms_out.astype(ms.float32)
    allclose_nparray(torch_out_float.detach().numpy(), ms_out_float.asnumpy(), rtol=0, atol=1e-2)

    torch_grad_float = torch_grad.to(torch.float32)
    ms_grad_float = ms_grad.astype(ms.float32)
    allclose_nparray(torch_grad_float.detach().numpy(), ms_grad_float.asnumpy(), rtol=0, atol=1e-2)
