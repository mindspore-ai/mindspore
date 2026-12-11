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
""" min op test case """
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
    """Generate random input data for testing"""
    return np.random.uniform(-1, 1, shape).astype(dtype)


class MSNetMin(Cell):
    """MindSpore network for min(input) operation"""
    def construct(self, x):
        return mint.min(x)


class MSNetMinDim(Cell):
    """MindSpore network for min(input, dim) operation"""
    def construct(self, x, dim, keepdim):
        return mint.min(x, dim, keepdim=keepdim)


class MSNetMinDimValues(Cell):
    """MindSpore network for min(input, dim) operation returning only values for backward"""
    def construct(self, x, dim, keepdim):
        return mint.min(x, dim, keepdim=keepdim)[0]


class MinModuleHelper:
    """Helper module for min(input)"""
    def __init__(self):
        self.pt_out = None

    def forward_pytorch_impl(self, pt_tensors):
        self.pt_out = torch.min(pt_tensors[0])
        return self.pt_out

    def grad_pytorch_impl(self, pt_tensors):
        x = pt_tensors[0]
        x.requires_grad = True
        out = torch.min(x)
        grad_out = torch.ones_like(out)
        out.backward(grad_out)
        return [x.grad]

    def forward_mindspore_impl(self, ms_tensors):
        net = MSNetMin()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        out = net(ms_tensors[0])
        return out

    def grad_mindspore_impl(self, ms_tensors):
        net = MSNetMin()
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")
        grad_out = ms.tensor(np.ones(self.pt_out.shape, dtype=np.float32), dtype=ms_tensors[0].dtype)
        grad = grad_net(ms_tensors[0], grad_out)
        return [grad[0]]


class MinDimModuleHelper:
    """Helper module for min(input, dim)"""
    def __init__(self):
        self.pt_out = None

    def forward_pytorch_impl(self, pt_tensors, dim, keepdim=False):
        self.pt_out = torch.min(pt_tensors[0], dim, keepdim=keepdim)
        return self.pt_out

    def grad_pytorch_impl(self, pt_tensors, dim, keepdim=False):
        x = pt_tensors[0]
        x.requires_grad = True
        out = torch.min(x, dim, keepdim=keepdim)[0]
        grad_out = torch.ones_like(out)
        out.backward(grad_out)
        return [x.grad]

    def forward_mindspore_impl(self, ms_tensors, dim, keepdim=False):
        net = MSNetMinDim()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        out = net(ms_tensors[0], dim, keepdim)
        return out

    def grad_mindspore_impl(self, ms_tensors, dim, keepdim=False):
        net = MSNetMinDimValues()
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")
        pt_values = self.pt_out[0]
        grad_out = ms.tensor(np.ones(pt_values.shape, dtype=np.float32), dtype=ms_tensors[0].dtype)
        grad = grad_net(ms_tensors[0], dim, keepdim, grad_out)
        return [grad[0]]


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_min_standard(mode):
    """
    Feature: Standard forward and backward functionality test for min(input)
    Description: Test basic functionality of mint.min function
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    ms_tensors = [ms.tensor(x)]
    pt_tensors = [torch.tensor(x)]
    test_module = MinModuleHelper()
    expect = test_module.forward_pytorch_impl(pt_tensors)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors)
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(),
                         rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dim', [0, 1, 2, -1])
@pytest.mark.parametrize('keepdim', [True, False])
def test_min_dim_standard(mode, dim, keepdim):
    """
    Feature: Standard forward and backward test for min(input, dim)
    Description: Test mint.min with dimension arguments
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    ms_tensors = [ms.tensor(x)]
    pt_tensors = [torch.tensor(x)]
    test_module = MinDimModuleHelper()
    expect = test_module.forward_pytorch_impl(pt_tensors, dim, keepdim)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, dim, keepdim)
    allclose_nparray(expect[0].detach().numpy(), ms_output[0].asnumpy(),
                     rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect[1].detach().numpy(), ms_output[1].asnumpy(),
                     rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, dim, keepdim)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, dim, keepdim)
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(),
                         rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_min_0d_to_8d(mode):
    """
    Feature: 0D to 8D tensor test
    Description: Test mint.min handling of 0D to 8D tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    shapes = [
        (), (2,), (2, 3), (2, 3, 4), (2, 2, 2, 2),
        (2, 2, 2, 2, 2), (2, 2, 2, 2, 2, 2),
        (2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2, 2, 2, 2)
    ]

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    for shape in shapes:
        x = generate_random_input(shape, dtype)
        ms_tensors = [ms.tensor(x)]
        pt_tensors = [torch.tensor(x)]
        test_module = MinModuleHelper()

        expect = test_module.forward_pytorch_impl(pt_tensors)
        ms_output = test_module.forward_mindspore_impl(ms_tensors)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                         rtol=0, atol=0, equal_nan=True)

        if needs_backward(dtype):
            expect_grad = test_module.grad_pytorch_impl(pt_tensors)
            ms_grad = test_module.grad_mindspore_impl(ms_tensors)
            allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(),
                             rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float32, np.float64, np.float16, np.int32,
    np.int64, np.int16, np.int8, np.uint8, np.bool_
])
def test_min_all_dtypes(mode, dtype):
    """
    Feature: All supported data types test
    Description: Test mint.min handling of all supported data types
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3, 4), dtype)
    ms_tensors = [ms.tensor(x)]
    pt_tensors = [torch.tensor(x)]
    test_module = MinModuleHelper()
    expect = test_module.forward_pytorch_impl(pt_tensors)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors)
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(),
                         rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_min_bf16(mode):
    """
    Feature: BF16 support test
    Description: Test mint.min handling of bfloat16 data type
    Expectation: Expect correct results
    """
    x = np.random.uniform(-1, 1, (2, 3, 4)).astype(np.float32)
    ms_tensors = [ms.tensor(x, dtype=ms.bfloat16)]
    pt_tensors = [torch.tensor(x, dtype=torch.bfloat16)]
    test_module = MinModuleHelper()
    expect = test_module.forward_pytorch_impl(pt_tensors)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors)
    allclose_nparray(expect.detach().float().numpy(), ms_output.float().asnumpy(),
                     rtol=0, atol=0, equal_nan=True)

    expect_grad = test_module.grad_pytorch_impl(pt_tensors)
    ms_grad = test_module.grad_mindspore_impl(ms_tensors)
    allclose_nparray(expect_grad[0].detach().float().numpy(), ms_grad[0].float().asnumpy(),
                     rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_min_vmap_support(mode, batch_size):
    """
    Feature: Vmap support test
    Description: Test mint.min support for vmap execution
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((batch_size, 3, 4), dtype)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    # 1. Test forward and backward for min(input) vmap
    pt_out = torch.vmap(torch.min)(pt_x)

    net = MSNetMin()
    vmap_net = ms.vmap(net, in_axes=0, out_axes=0)
    if mode == 'KBK':
        vmap_net = jit(vmap_net, backend="ms_backend", jit_level="O0")

    ms_out = vmap_net(ms_x)
    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(),
                     rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        pt_x_grad_1 = torch.tensor(x, requires_grad=True)
        pt_out_grad_1 = torch.vmap(torch.min)(pt_x_grad_1)
        pt_out_grad_1.backward(torch.ones_like(pt_out_grad_1))

        vmap_grad_net = GradOfAllInputs(vmap_net)
        vmap_grad_net.set_train()
        if mode == 'KBK':
            vmap_grad_net = jit(vmap_grad_net, backend="ms_backend", jit_level="O0")
        grad_out_1 = ms.tensor(np.ones(pt_out.shape, dtype=np.float32), dtype=ms_x.dtype)
        ms_grad_1 = vmap_grad_net(ms_x, grad_out_1)

        allclose_nparray(pt_x_grad_1.grad.detach().numpy(), ms_grad_1[0].asnumpy(),
                         rtol=0, atol=0, equal_nan=True)

    # 2. Test forward and backward for min(input, dim) vmap
    pt_out_dim = torch.vmap(lambda t: torch.min(t, dim=1))(pt_x)

    net_dim = MSNetMinDim()
    vmap_net_dim = ms.vmap(net_dim, in_axes=(0, None, None), out_axes=(0, 0))
    if mode == 'KBK':
        vmap_net_dim = jit(vmap_net_dim, backend="ms_backend", jit_level="O0")

    ms_out_dim = vmap_net_dim(ms_x, 1, False)
    allclose_nparray(pt_out_dim[0].detach().numpy(), ms_out_dim[0].asnumpy(),
                     rtol=0, atol=0, equal_nan=True)
    allclose_nparray(pt_out_dim[1].detach().numpy(), ms_out_dim[1].asnumpy(),
                     rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        pt_x_grad_2 = torch.tensor(x, requires_grad=True)
        pt_out_grad_2 = torch.vmap(lambda t: torch.min(t, dim=1)[0])(pt_x_grad_2)
        pt_out_grad_2.backward(torch.ones_like(pt_out_grad_2))

        net_dim_values = MSNetMinDimValues()
        vmap_net_dim_values = ms.vmap(net_dim_values, in_axes=(0, None, None), out_axes=0)
        vmap_grad_net_dim = GradOfAllInputs(vmap_net_dim_values)
        vmap_grad_net_dim.set_train()
        if mode == 'KBK':
            vmap_grad_net_dim = jit(vmap_grad_net_dim, backend="ms_backend", jit_level="O0")

        grad_out_2 = ms.tensor(np.ones(pt_out_dim[0].shape, dtype=np.float32), dtype=ms_x.dtype)
        ms_grad_2 = vmap_grad_net_dim(ms_x, 1, False, grad_out_2)

        allclose_nparray(pt_x_grad_2.grad.detach().numpy(), ms_grad_2[0].asnumpy(),
                         rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_min_contiguous(mode):
    """
    Feature: Non-contiguous tensor test
    Description: Test mint.min with non-contiguous memory layouts
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((3, 4, 5), dtype)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    pt_x_base = torch.tensor(x)
    pt_x = torch.transpose(pt_x_base, 0, 1)
    assert not pt_x.is_contiguous()

    test_module = MinDimModuleHelper()
    expect = test_module.forward_pytorch_impl([pt_x], 2)
    ms_output = test_module.forward_mindspore_impl([ms_x], 2)

    allclose_nparray(expect[0].detach().numpy(), ms_output[0].asnumpy(),
                     rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect[1].detach().numpy(), ms_output[1].asnumpy(),
                     rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl([pt_x], 2)
        ms_grad = test_module.grad_mindspore_impl([ms_x], 2)
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(),
                         rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.skip(reason="Framework bug: argmax_with_value InferShape cannot deal "
                         "with empty input currently. Skipped until MS core fixes it.")
def test_min_empty_tensor(mode):
    """
    Feature: Empty tensor test
    Description: Test mint.min handling of empty tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((0, 3, 4), dtype)
    ms_tensors = [ms.tensor(x)]
    pt_tensors = [torch.tensor(x)]
    test_module = MinDimModuleHelper()

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_module.forward_pytorch_impl(pt_tensors, 1)
    ms_output = test_module.forward_mindspore_impl(ms_tensors, 1)

    allclose_nparray(expect[0].detach().numpy(), ms_output[0].asnumpy(),
                     rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect[1].detach().numpy(), ms_output[1].asnumpy(),
                     rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 1)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 1)
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(),
                         rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_min_nan_inf(mode):
    """
    Feature: NaN and Inf values test
    Description: Test mint.min handling of NaN and Inf values
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = np.array([[1.0, np.nan], [np.inf, -np.inf]], dtype=dtype)
    ms_tensors = [ms.tensor(x)]
    pt_tensors = [torch.tensor(x)]
    test_module = MinModuleHelper()
    expect = test_module.forward_pytorch_impl(pt_tensors)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors)
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(),
                         rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_min_input_range_validation(mode):
    """
    Feature: Input range validation test
    Description: Test mint.min validation of input value ranges
    Expectation: Expect correct results
    """
    dtype = np.float32

    # Test extremely large values
    x_large = np.array([[1e38, -1e38], [1e20, -1e20]], dtype=dtype)
    ms_tensors_large = [ms.tensor(x_large)]
    pt_tensors_large = [torch.tensor(x_large)]
    test_module = MinModuleHelper()
    expect_large = test_module.forward_pytorch_impl(pt_tensors_large)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output_large = test_module.forward_mindspore_impl(ms_tensors_large)
    allclose_nparray(expect_large.detach().numpy(), ms_output_large.asnumpy(),
                     rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        expect_large_grad = test_module.grad_pytorch_impl(pt_tensors_large)
        ms_large_grad = test_module.grad_mindspore_impl(ms_tensors_large)
        allclose_nparray(expect_large_grad[0].detach().numpy(), ms_large_grad[0].asnumpy(),
                         rtol=0, atol=0, equal_nan=True)

    # Test extremely small values
    x_small = np.array([[1e-38, -1e-38], [1e-20, -1e-20]], dtype=dtype)
    ms_tensors_small = [ms.tensor(x_small)]
    pt_tensors_small = [torch.tensor(x_small)]

    test_module_small = MinModuleHelper()
    expect_small = test_module_small.forward_pytorch_impl(pt_tensors_small)
    ms_output_small = test_module_small.forward_mindspore_impl(ms_tensors_small)
    allclose_nparray(expect_small.detach().numpy(), ms_output_small.asnumpy(),
                     rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        expect_small_grad = test_module_small.grad_pytorch_impl(pt_tensors_small)
        ms_small_grad = test_module_small.grad_mindspore_impl(ms_tensors_small)
        allclose_nparray(expect_small_grad[0].detach().numpy(), ms_small_grad[0].asnumpy(),
                         rtol=0, atol=0, equal_nan=True)
