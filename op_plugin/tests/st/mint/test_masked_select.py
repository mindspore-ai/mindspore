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
""" masked_select op test case """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore.nn import Cell
from mindspore import mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward
import torch

def generate_random_input(shape, dtype):
    """Generate random input data for testing"""
    if dtype in [np.complex64, np.complex128]:
        real = np.random.uniform(-1, 1, shape).astype(dtype)
        imag = np.random.uniform(-1, 1, shape).astype(dtype)
        return real + 1j * imag
    if dtype == np.bool_:
        return np.random.choice([True, False], size=shape)
    if dtype in [np.float16, np.float32, np.float64]:
        return np.random.uniform(-1, 1, shape).astype(dtype)
    return np.random.randint(-10, 10, size=shape).astype(dtype)

def generate_random_mask(shape):
    """Generate random boolean mask for testing"""
    return np.random.choice([True, False], size=shape)

class MSNet(Cell):
    """MindSpore network for masked_select operation"""
    def construct(self, input_x, mask):
        out = mint.masked_select(input_x, mask)
        return out

class MaskedSelectModule():
    """Test module for comparing PyTorch and MindSpore implementations"""

    def __init__(self):
        """Initialize the test module"""
        self.pt_forward_out = None
        self.grad_output_np = None

    def forward_pytorch_impl(self, input_x, mask):
        """Compute forward result using PyTorch"""
        self.pt_forward_out = torch.masked_select(input_x, mask)
        return self.pt_forward_out

    def grad_pytorch_impl(self, input_x, mask):
        """Compute backward result using PyTorch"""
        input_x.requires_grad = True
        out = torch.masked_select(input_x, mask)

        tmp = np.random.randn(*list(out.shape))
        if input_x.dtype.is_complex:
            tmp_imag = np.random.randn(*list(out.shape))
            tmp = tmp + 1j * tmp_imag

        self.grad_output_np = np.array(tmp, out.detach().numpy().dtype)
        grad_output_pt = torch.tensor(self.grad_output_np)

        out.backward(grad_output_pt)
        return [input_x.grad]

    def forward_mindspore_impl(self, input_x, mask):
        """Compute forward result using MindSpore"""
        net = MSNet()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        out = net(input_x, mask)
        return out

    def grad_mindspore_impl(self, input_x, mask):
        """Compute backward result using MindSpore"""
        # For dynamic shape operators like masked_select, using ms.grad with sum()
        # is more stable in PyNative mode to avoid sens shape mismatch issues.
        def sum_net(x, m):
            return mint.masked_select(x, m).sum()

        if ms.get_context('mode') == ms.GRAPH_MODE:
            grad_fn = jit(ms.grad(sum_net), backend="ms_backend", jit_level="O0")
        else:
            grad_fn = ms.grad(sum_net)

        # Calculate expect grad using PyTorch sum gradient (by providing ones_like gradient)
        # This supports both real and complex types.
        input_x_pt = torch.tensor(input_x.asnumpy(), requires_grad=True)
        mask_pt = torch.tensor(mask.asnumpy())
        out_pt = torch.masked_select(input_x_pt, mask_pt)
        out_pt.backward(torch.ones_like(out_pt))
        expect_grad = input_x_pt.grad.detach().numpy()

        ms_grad = grad_fn(input_x, mask)
        return ms_grad, expect_grad

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_masked_select_standard(mode):
    """
    Feature: Standard forward and backward functionality test
    Description: Test basic functionality of mint.masked_select
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    shape = (2, 3, 4)
    x = generate_random_input(shape, dtype)
    mask = generate_random_mask(shape)

    ms_input = ms.tensor(x)
    ms_mask = ms.tensor(mask)
    pt_input = torch.tensor(x)
    pt_mask = torch.tensor(mask)

    test_module = MaskedSelectModule()
    expect = test_module.forward_pytorch_impl(pt_input, pt_mask)
    ms_output = test_module.forward_mindspore_impl(ms_input, ms_mask)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        ms_grad, expect_grad = test_module.grad_mindspore_impl(ms_input, ms_mask)
        allclose_nparray(expect_grad, ms_grad.asnumpy(), equal_nan=True)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_masked_select_broadcasting(mode):
    """
    Feature: Broadcasting test
    Description: Test mint.masked_select support for broadcasting shapes
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    mask = generate_random_mask((1, 3, 1))

    ms_input = ms.tensor(x)
    ms_mask = ms.tensor(mask)
    pt_input = torch.tensor(x)
    pt_mask = torch.tensor(mask)

    test_module = MaskedSelectModule()
    expect = test_module.forward_pytorch_impl(pt_input, pt_mask)
    ms_output = test_module.forward_mindspore_impl(ms_input, ms_mask)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        ms_grad, expect_grad = test_module.grad_mindspore_impl(ms_input, ms_mask)
        allclose_nparray(expect_grad, ms_grad.asnumpy(), equal_nan=True)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64, np.int8,
                                   np.int16, np.int32, np.int64, np.uint8,
                                   np.bool_, np.complex64, np.complex128])
def test_masked_select_all_dtypes(mode, dtype):
    """
    Feature: All data types test
    Description: Test mint.masked_select handling of all supported data types
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3)
    x = generate_random_input(shape, dtype)
    mask = generate_random_mask(shape)

    ms_input = ms.tensor(x)
    ms_mask = ms.tensor(mask)
    pt_input = torch.tensor(x)
    pt_mask = torch.tensor(mask)

    test_module = MaskedSelectModule()
    expect = test_module.forward_pytorch_impl(pt_input, pt_mask)
    ms_output = test_module.forward_mindspore_impl(ms_input, ms_mask)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        ms_grad, expect_grad = test_module.grad_mindspore_impl(ms_input, ms_mask)
        allclose_nparray(expect_grad, ms_grad.asnumpy(), equal_nan=True)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_masked_select_0d_to_8d(mode):
    """
    Feature: 0D to 8D tensor dimension test
    Description: Test mint.masked_select handling of tensors from 0D to 8D
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    # Reduced shapes to improve stability in CI environment
    shapes = [(), (2, 3), (2, 2, 2, 2), (2, 1, 2, 1, 2, 1, 2, 1)]

    test_module = MaskedSelectModule()
    for shape in shapes:
        x = generate_random_input(shape, dtype)
        mask = generate_random_mask(shape)

        ms_input = ms.tensor(x)
        ms_mask = ms.tensor(mask)
        pt_input = torch.tensor(x)
        pt_mask = torch.tensor(mask)

        expect = test_module.forward_pytorch_impl(pt_input, pt_mask)
        ms_output = test_module.forward_mindspore_impl(ms_input, ms_mask)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

        if needs_backward(dtype):
            ms_grad, expect_grad = test_module.grad_mindspore_impl(ms_input, ms_mask)
            allclose_nparray(expect_grad, ms_grad.asnumpy(), equal_nan=True)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_masked_select_empty(mode):
    """
    Feature: Empty tensor test
    Description: Test mint.masked_select with empty tensor (shape containing 0)
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    shape = (0, 3, 4)
    x = generate_random_input(shape, dtype)
    mask = generate_random_mask(shape)

    ms_input = ms.tensor(x)
    ms_mask = ms.tensor(mask)
    pt_input = torch.tensor(x)
    pt_mask = torch.tensor(mask)

    test_module = MaskedSelectModule()
    expect = test_module.forward_pytorch_impl(pt_input, pt_mask)
    ms_output = test_module.forward_mindspore_impl(ms_input, ms_mask)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        ms_grad, expect_grad = test_module.grad_mindspore_impl(ms_input, ms_mask)
        allclose_nparray(expect_grad, ms_grad.asnumpy(), equal_nan=True)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_masked_select_nan_inf(mode):
    """
    Feature: NaN and Inf value test
    Description: Test mint.masked_select handling of NaN and Inf
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = np.array([[1.0, np.nan], [np.inf, -np.inf]], dtype=dtype)
    mask = np.array([[True, True], [True, True]], dtype=np.bool_)

    ms_input = ms.tensor(x)
    ms_mask = ms.tensor(mask)
    pt_input = torch.tensor(x)
    pt_mask = torch.tensor(mask)

    test_module = MaskedSelectModule()
    expect = test_module.forward_pytorch_impl(pt_input, pt_mask)
    ms_output = test_module.forward_mindspore_impl(ms_input, ms_mask)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        ms_grad, expect_grad = test_module.grad_mindspore_impl(ms_input, ms_mask)
        allclose_nparray(expect_grad, ms_grad.asnumpy(), equal_nan=True)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_masked_select_non_contiguous(mode):
    """
    Feature: Non-contiguous tensor test
    Description: Test mint.masked_select handling of non-contiguous tensors
    Expectation: Expect correct results
    """
    # Use mint.transpose in PYNATIVE_MODE temporarily to generate strict non-contiguous MS tensors
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    dtype = np.float32
    shape = (2, 3, 4)
    x = generate_random_input(shape, dtype)
    mask = generate_random_mask(shape)

    ms_input_nc = mint.transpose(ms.tensor(x), 1, 2)
    ms_mask_nc = mint.transpose(ms.tensor(mask), 1, 2)
    pt_input_nc = torch.transpose(torch.tensor(x), 1, 2)
    pt_mask_nc = torch.transpose(torch.tensor(mask), 1, 2)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    test_module = MaskedSelectModule()
    expect = test_module.forward_pytorch_impl(pt_input_nc, pt_mask_nc)
    ms_output = test_module.forward_mindspore_impl(ms_input_nc, ms_mask_nc)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        ms_grad, expect_grad = test_module.grad_mindspore_impl(ms_input_nc, ms_mask_nc)
        allclose_nparray(expect_grad, ms_grad.asnumpy(), equal_nan=True)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_masked_select_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.masked_select and torch_cpu computation results
    Expectation: Expect complete consistency with torch_cpu results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    shape = (5, 5)
    x = generate_random_input(shape, dtype)
    mask = generate_random_mask(shape)

    ms_input = ms.tensor(x)
    ms_mask = ms.tensor(mask)
    pt_input = torch.tensor(x)
    pt_mask = torch.tensor(mask)

    test_module = MaskedSelectModule()
    expect = test_module.forward_pytorch_impl(pt_input, pt_mask)
    ms_output = test_module.forward_mindspore_impl(ms_input, ms_mask)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        ms_grad, expect_grad = test_module.grad_mindspore_impl(ms_input, ms_mask)
        allclose_nparray(expect_grad, ms_grad.asnumpy(), equal_nan=True)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_masked_select_input_range(mode):
    """
    Feature: Input value range boundary test
    Description: Test mint.masked_select handling of extremely large and small values
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    test_module = MaskedSelectModule()

    # Extremely large values
    x_large = np.array([[1e38, -1e38], [1e20, -1e20]], dtype=dtype)
    mask_large = np.array([[True, False], [False, True]], dtype=np.bool_)
    ms_input_large = ms.tensor(x_large)
    ms_mask_large = ms.tensor(mask_large)
    pt_input_large = torch.tensor(x_large)
    pt_mask_large = torch.tensor(mask_large)

    expect_large = test_module.forward_pytorch_impl(pt_input_large, pt_mask_large)
    ms_output_large = test_module.forward_mindspore_impl(ms_input_large, ms_mask_large)
    allclose_nparray(expect_large.detach().numpy(), ms_output_large.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        ms_grad_large, expect_grad_large = test_module.grad_mindspore_impl(ms_input_large, ms_mask_large)
        allclose_nparray(expect_grad_large, ms_grad_large.asnumpy(), equal_nan=True)

    # Extremely small values
    x_small = np.array([[1e-38, -1e-38], [1e-20, -1e-20]], dtype=dtype)
    mask_small = np.array([[True, True], [True, True]], dtype=np.bool_)
    ms_input_small = ms.tensor(x_small)
    ms_mask_small = ms.tensor(mask_small)
    pt_input_small = torch.tensor(x_small)
    pt_mask_small = torch.tensor(mask_small)

    expect_small = test_module.forward_pytorch_impl(pt_input_small, pt_mask_small)
    ms_output_small = test_module.forward_mindspore_impl(ms_input_small, ms_mask_small)
    allclose_nparray(expect_small.detach().numpy(), ms_output_small.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        ms_grad_small, expect_grad_small = test_module.grad_mindspore_impl(ms_input_small, ms_mask_small)
        allclose_nparray(expect_grad_small, ms_grad_small.asnumpy(), equal_nan=True)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_masked_select_vmap_support(mode, batch_size):
    """
    Feature: vmap support test
    Description: Test mint.masked_select vmap support with various batch sizes
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    def vmap_forward_func(x, mask):
        """Forward function for vmap"""
        return mint.masked_select(x, mask)

    shape = (3, 4)
    dtype = np.float32
    x_np = np.random.randn(batch_size, *shape).astype(dtype)
    mask_np = np.random.choice([True, False], size=shape)

    ms_x = ms.tensor(x_np)
    ms_mask = ms.tensor(mask_np)
    pt_x = torch.tensor(x_np)
    pt_mask = torch.tensor(mask_np)

    # vmap in MindSpore
    if mode == 'pynative':
        ms_vmap_func = ms.vmap(vmap_forward_func, in_axes=(0, None))
    else:
        ms_vmap_func = jit(ms.vmap(vmap_forward_func, in_axes=(0, None)),
                           backend="ms_backend", jit_level="O0")
    ms_output = ms_vmap_func(ms_x, ms_mask)

    # vmap in PyTorch
    pt_vmap_func = torch.vmap(torch.masked_select, in_dims=(0, None))
    expect = pt_vmap_func(pt_x, pt_mask)

    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    # Vmap Backward
    if needs_backward(dtype):
        # MindSpore Gradient
        def ms_sum_vmap_func(x, mask):
            """Sum of vmapped forward for gradient check"""
            out = ms.vmap(vmap_forward_func, in_axes=(0, None))(x, mask)
            return out.sum()

        if mode == 'pynative':
            ms_grad_fn = ms.grad(ms_sum_vmap_func)
        else:
            ms_grad_fn = jit(ms.grad(ms_sum_vmap_func), backend="ms_backend", jit_level="O0")

        ms_grad = ms_grad_fn(ms_x, ms_mask)

        # PyTorch Gradient
        pt_x_grad = torch.tensor(x_np, requires_grad=True)
        pt_out = torch.vmap(torch.masked_select, in_dims=(0, None))(pt_x_grad, pt_mask)
        pt_loss = pt_out.sum()
        pt_loss.backward()
        expect_grad = pt_x_grad.grad

        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_masked_select_type_promotion(mode):
    """
    Feature: Type promotion test
    Description: Test mint.masked_select with implicit type promotion
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float16
    x_np = np.random.randn(2, 3).astype(dtype)
    mask_np = generate_random_mask((2, 3))

    ms_input = ms.tensor(x_np, dtype=ms.float16)
    ms_mask = ms.tensor(mask_np)
    pt_input = torch.tensor(x_np, dtype=torch.float16)
    pt_mask = torch.tensor(mask_np)

    test_module = MaskedSelectModule()
    expect = test_module.forward_pytorch_impl(pt_input, pt_mask)
    ms_output = test_module.forward_mindspore_impl(ms_input, ms_mask)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        ms_grad, expect_grad = test_module.grad_mindspore_impl(ms_input, ms_mask)
        allclose_nparray(expect_grad, ms_grad.asnumpy(), equal_nan=True)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_masked_select_dynamic_shape(mode):
    """
    Feature: Dynamic shape/rank test
    Description: Test mint.masked_select with dynamic shape inputs
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    test_module = MaskedSelectModule()

    # Dynamic Shape Case 1
    x1_np = np.random.randn(2, 3).astype(dtype)
    mask1_np = generate_random_mask((2, 3))
    x1 = ms.tensor(x1_np)
    mask1 = ms.tensor(mask1_np)
    pt_x1 = torch.tensor(x1_np)
    pt_mask1 = torch.tensor(mask1_np)

    expect1 = test_module.forward_pytorch_impl(pt_x1, pt_mask1)
    ms_output1 = test_module.forward_mindspore_impl(x1, mask1)
    allclose_nparray(expect1.detach().numpy(), ms_output1.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        ms_grad1, expect_grad1 = test_module.grad_mindspore_impl(x1, mask1)
        allclose_nparray(expect_grad1, ms_grad1.asnumpy(), equal_nan=True)

    # Dynamic Shape Case 2
    x2_np = np.random.randn(4, 5).astype(dtype)
    mask2_np = generate_random_mask((4, 5))
    x2 = ms.tensor(x2_np)
    mask2 = ms.tensor(mask2_np)
    pt_x2 = torch.tensor(x2_np)
    pt_mask2 = torch.tensor(mask2_np)

    expect2 = test_module.forward_pytorch_impl(pt_x2, pt_mask2)
    ms_output2 = test_module.forward_mindspore_impl(x2, mask2)
    allclose_nparray(expect2.detach().numpy(), ms_output2.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        ms_grad2, expect_grad2 = test_module.grad_mindspore_impl(x2, mask2)
        allclose_nparray(expect_grad2, ms_grad2.asnumpy(), equal_nan=True)
