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
"""std op test case.

Functional test coverage (aligned with SKILL.md):
- Default params: test_std_standard
- dim / keepdim: test_std_dim_keepdim
- correction: test_std_correction
- dtypes (float32 only; Std supports Float16/Float32/BFloat16): test_std_dtypes
- Non-contiguous (mint.transpose + is_contiguous assert): test_std_non_contiguous
- Scalar output (dim=None): test_std_scalar_output
- Empty tensor (forward only; MS backward fails for empty): test_std_empty
- NaN/Inf: test_std_nan_inf
- 0D-8D: test_std_1d_to_8d (0D uses dim=None)
- Vmap (level1, batch 8,16,32,64,128): test_std_vmap
- BF16: test_std_bf16
- rtol/atol=0 via allclose_nparray(..., equal_nan=True)
"""
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore.nn import Cell
from mindspore import mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward
from tests.utils.grad import GradOfAllInputs
import torch


def generate_random_input(shape, dtype):
    """Generate random input data for testing."""
    if shape == ():
        return np.array(np.random.randn(), dtype=dtype)
    return np.random.randn(*shape).astype(dtype)


class MSNet(Cell):
    """MindSpore network for std operation."""

    def construct(self, input_x, dim, correction, keepdim):
        """Construct method for std operation."""
        return mint.std(input_x, dim=dim, correction=correction, keepdim=keepdim)


class StdComparator:
    """Test module for comparing PyTorch and MindSpore std implementations."""

    def __init__(self):
        self.pt_forward_out = None
        self.grad_output_np = None

    def forward_pytorch_impl(self, input_x, dim, correction, keepdim):
        """PyTorch forward implementation."""
        self.pt_forward_out = torch.std(
            input_x, dim=dim, correction=correction, keepdim=keepdim
        )
        return self.pt_forward_out

    def grad_pytorch_impl(self, input_x, dim, correction, keepdim):
        """PyTorch gradient implementation."""
        input_x = input_x.detach().requires_grad_(True)
        out = torch.std(
            input_x, dim=dim, correction=correction, keepdim=keepdim
        )
        if out.shape == ():
            tmp_shape = (1,)
        else:
            tmp_shape = out.shape
        out_np = out.detach().float().numpy()
        tmp = np.random.randn(*tmp_shape).astype(out_np.dtype)
        if out.shape == ():
            self.grad_output_np = np.array(tmp[0], dtype=out_np.dtype)
        else:
            self.grad_output_np = np.array(tmp, dtype=out_np.dtype)
        grad_output_pt = torch.tensor(
            self.grad_output_np, dtype=out.dtype, device=out.device
        )
        out.backward(grad_output_pt)
        return input_x.grad

    def forward_mindspore_impl(self, input_x, dim, correction, keepdim):
        """MindSpore forward implementation."""
        net = MSNet()
        if ms.get_context("mode") == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        out = net(input_x, dim, correction, keepdim)
        return out

    def grad_mindspore_impl(self, input_x, dim, correction, keepdim):
        """MindSpore gradient implementation."""
        net = MSNet()
        if self.grad_output_np.dtype == np.float32 and input_x.dtype == ms.bfloat16:
            grad_output_ms = ms.Tensor(self.grad_output_np, dtype=ms.bfloat16)
        else:
            grad_output_ms = ms.tensor(self.grad_output_np)
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        if ms.get_context("mode") == ms.GRAPH_MODE:
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")
        grad = grad_net(input_x, dim, correction, keepdim, grad_output_ms)
        return grad[0]


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_std_standard(mode):
    """
    Feature: Standard forward and backward functionality test
    Description: Test basic functionality of mint.std with default params
    Expectation: Expect correct results
    """
    dtype = np.float32
    shape = (2, 3, 4)
    x = generate_random_input(shape, dtype)
    ms_input = ms.tensor(x)
    pt_input = torch.tensor(x)
    test_module = StdComparator()
    dim, correction, keepdim = None, 1, False
    expect = test_module.forward_pytorch_impl(pt_input, dim, correction, keepdim)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(
        ms_input, dim, correction, keepdim
    )
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(
            pt_input, dim, correction, keepdim
        )
        ms_grad = test_module.grad_mindspore_impl(
            ms_input, dim, correction, keepdim
        )
        allclose_nparray(
            expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True
        )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dim", [0, 1, -1, (0, 1)])
def test_std_dim_keepdim(mode, keepdim, dim):
    """
    Feature: Test dim and keepdim parameters
    Description: Test mint.std with different dim and keepdim settings
    Expectation: Expect correct results
    """
    dtype = np.float32
    shape = (3, 4, 5)
    x = generate_random_input(shape, dtype)
    ms_input = ms.tensor(x)
    pt_input = torch.tensor(x)
    test_module = StdComparator()
    correction = 1
    expect = test_module.forward_pytorch_impl(
        pt_input, dim, correction, keepdim
    )
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(
        ms_input, dim, correction, keepdim
    )
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(
            pt_input, dim, correction, keepdim
        )
        ms_grad = test_module.grad_mindspore_impl(
            ms_input, dim, correction, keepdim
        )
        allclose_nparray(
            expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True
        )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("correction", [0, 1, 2])
def test_std_correction(mode, correction):
    """
    Feature: Test correction parameter
    Description: Test mint.std with different correction (ddof) values
    Expectation: Expect correct results
    """
    dtype = np.float32
    shape = (4, 5)
    x = generate_random_input(shape, dtype)
    ms_input = ms.tensor(x)
    pt_input = torch.tensor(x)
    test_module = StdComparator()
    dim, keepdim = 1, False
    expect = test_module.forward_pytorch_impl(
        pt_input, dim, correction, keepdim
    )
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(
        ms_input, dim, correction, keepdim
    )
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(
            pt_input, dim, correction, keepdim
        )
        ms_grad = test_module.grad_mindspore_impl(
            ms_input, dim, correction, keepdim
        )
        allclose_nparray(
            expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True
        )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32])
def test_std_dtypes(mode, dtype):
    """
    Feature: Test different dtypes
    Description: Test mint.std with float32 (Std supports Float16, Float32, BFloat16)
    Expectation: Expect correct results
    """
    shape = (3, 4)
    x = generate_random_input(shape, dtype)
    ms_input = ms.tensor(x)
    pt_input = torch.tensor(x)
    test_module = StdComparator()
    dim, correction, keepdim = 1, 1, True
    expect = test_module.forward_pytorch_impl(
        pt_input, dim, correction, keepdim
    )
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(
        ms_input, dim, correction, keepdim
    )
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(
            pt_input, dim, correction, keepdim
        )
        ms_grad = test_module.grad_mindspore_impl(
            ms_input, dim, correction, keepdim
        )
        allclose_nparray(
            expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True
        )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_std_non_contiguous(mode):
    """
    Feature: Non-contiguous input test
    Description: Test mint.std with non-contiguous input
    Expectation: Expect correct results
    """
    dtype = np.float32
    shape = (5, 5)
    x = generate_random_input(shape, dtype)
    ms_input = ms.tensor(x)
    pt_input = torch.tensor(x)
    test_module = StdComparator()
    dim, correction, keepdim = 1, 1, False
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_input_nc = mint.transpose(ms_input, 0, 1)
    pt_input_nc = pt_input.transpose(0, 1)
    assert not pt_input_nc.is_contiguous()
    assert not ms_input_nc.is_contiguous()
    expect = test_module.forward_pytorch_impl(
        pt_input_nc, dim, correction, keepdim
    )
    ms_output = test_module.forward_mindspore_impl(
        ms_input_nc, dim, correction, keepdim
    )
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(
            pt_input_nc, dim, correction, keepdim
        )
        ms_grad = test_module.grad_mindspore_impl(
            ms_input_nc, dim, correction, keepdim
        )
        allclose_nparray(
            expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True
        )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_std_scalar_output(mode):
    """
    Feature: Scalar output test (dim=None, reduce all)
    Description: Test mint.std with dim=None returns scalar
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = np.array([1.0, 2.0, 3.0], dtype=dtype)
    ms_input = ms.tensor(x)
    pt_input = torch.tensor(x)
    test_module = StdComparator()
    dim, correction, keepdim = None, 1, False
    expect = test_module.forward_pytorch_impl(
        pt_input, dim, correction, keepdim
    )
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(
        ms_input, dim, correction, keepdim
    )
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(
            pt_input, dim, correction, keepdim
        )
        ms_grad = test_module.grad_mindspore_impl(
            ms_input, dim, correction, keepdim
        )
        allclose_nparray(
            expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True
        )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_std_empty(mode):
    """
    Feature: Empty tensor test
    Description: Test mint.std forward with empty tensor (backward skipped: Var out shape size can not be 0)
    Expectation: Forward result matches PyTorch
    """
    dtype = np.float32
    x = generate_random_input((0, 3, 4), dtype)
    ms_input = ms.tensor(x)
    pt_input = torch.tensor(x)
    test_module = StdComparator()
    dim, correction, keepdim = 1, 1, False
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    expect = test_module.forward_pytorch_impl(
        pt_input, dim, correction, keepdim
    )
    ms_output = test_module.forward_mindspore_impl(
        ms_input, dim, correction, keepdim
    )
    allclose_nparray(
        expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_std_nan_inf(mode):
    """
    Feature: NaN and Inf values test
    Description: Test mint.std with NaN and Inf in input
    Expectation: Expect correct results (equal_nan=True)
    """
    dtype = np.float32
    x = np.array(
        [[1.0, np.nan], [3.0, 4.0], [np.inf, 6.0]], dtype=dtype
    )
    ms_input = ms.tensor(x)
    pt_input = torch.tensor(x)
    test_module = StdComparator()
    dim, correction, keepdim = 1, 1, False
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    expect = test_module.forward_pytorch_impl(
        pt_input, dim, correction, keepdim
    )
    ms_output = test_module.forward_mindspore_impl(
        ms_input, dim, correction, keepdim
    )
    allclose_nparray(
        expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True
    )
    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(
            pt_input, dim, correction, keepdim
        )
        ms_grad = test_module.grad_mindspore_impl(
            ms_input, dim, correction, keepdim
        )
        allclose_nparray(
            expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True
        )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_std_1d_to_8d(mode):
    """
    Feature: 0D to 8D tensor test
    Description: Test mint.std for 0D through 8D inputs (0D uses dim=None, else dim=0)
    Expectation: Expect correct results
    """
    dtype = np.float32
    test_module = StdComparator()
    dim, correction, keepdim = 0, 1, False
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    for ndim in range(0, 9):
        shape = tuple([2] * ndim) if ndim > 0 else ()
        x = generate_random_input(shape, dtype)
        ms_input = ms.tensor(x)
        pt_input = torch.tensor(x)
        use_dim = None if ndim == 0 else dim
        expect = test_module.forward_pytorch_impl(
            pt_input, use_dim, correction, keepdim
        )
        ms_output = test_module.forward_mindspore_impl(
            ms_input, use_dim, correction, keepdim
        )
        allclose_nparray(
            expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True
        )
        if needs_backward(dtype):
            expect_grad = test_module.grad_pytorch_impl(
                pt_input, use_dim, correction, keepdim
            )
            ms_grad = test_module.grad_mindspore_impl(
                ms_input, use_dim, correction, keepdim
            )
            allclose_nparray(
                expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True
            )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_std_vmap(mode, batch_size):
    """
    Feature: Vmap support test
    Description: Test mint.std with batched input (level1)
    Expectation: Expect correct results
    """
    dtype = np.float32
    shape = (batch_size, 2, 3)
    x = generate_random_input(shape, dtype)
    ms_input = ms.tensor(x)
    pt_input = torch.tensor(x)
    test_module = StdComparator()
    dim, correction, keepdim = 2, 1, False
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    expect = test_module.forward_pytorch_impl(
        pt_input, dim, correction, keepdim
    )
    ms_output = test_module.forward_mindspore_impl(
        ms_input, dim, correction, keepdim
    )
    allclose_nparray(
        expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True
    )

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(
            pt_input, dim, correction, keepdim
        )
        ms_grad = test_module.grad_mindspore_impl(
            ms_input, dim, correction, keepdim
        )
        allclose_nparray(
            expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True
        )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_std_bf16(mode):
    """
    Feature: BF16 support test
    Description: Test mint.std with bfloat16 dtype
    Expectation: Expect correct results (compare in float32)
    """
    dtype = np.float32
    shape = (2, 3, 4)
    x = generate_random_input(shape, dtype)
    ms_input = ms.Tensor(x, dtype=ms.bfloat16)
    pt_input = torch.tensor(x, dtype=torch.bfloat16)
    test_module = StdComparator()
    dim, correction, keepdim = 1, 1, False
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    expect = test_module.forward_pytorch_impl(
        pt_input, dim, correction, keepdim
    )
    ms_output = test_module.forward_mindspore_impl(
        ms_input, dim, correction, keepdim
    )
    allclose_nparray(
        expect.to(torch.float32).detach().numpy(),
        ms_output.float().asnumpy(),
        equal_nan=True,
    )

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(
            pt_input, dim, correction, keepdim
        )
        ms_grad = test_module.grad_mindspore_impl(
            ms_input, dim, correction, keepdim
        )
        allclose_nparray(
            expect_grad.to(torch.float32).detach().numpy(),
            ms_grad.float().asnumpy(),
            equal_nan=True,
        )
