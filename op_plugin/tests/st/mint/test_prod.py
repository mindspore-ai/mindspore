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
""" prod op test case """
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
    if dtype in [np.complex64, np.complex128]:
        real = np.random.uniform(-1, 1, shape).astype(np.float32)
        imag = np.random.uniform(-1, 1, shape).astype(np.float32)
        return (real + 1j * imag).astype(dtype)
    return np.random.uniform(-1, 1, shape).astype(dtype)


class MSNet(Cell):
    """MindSpore network for prod operation"""
    def __init__(self, dim=None, keepdim=False, dtype=None):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim
        self.dtype = dtype

    def construct(self, x):
        kwargs = {}
        if self.dtype is not None:
            kwargs['dtype'] = self.dtype
        if self.dim is not None:
            out = mint.prod(x, dim=self.dim, keepdim=self.keepdim, **kwargs)
        else:
            out = mint.prod(x, **kwargs)
        return out


class ProdFactory:
    """Test module for comparing PyTorch and MindSpore implementations"""
    def __init__(self, dim=None, keepdim=False, dtype=None, ms_dtype_attr=None):
        self.dim = dim
        self.keepdim = keepdim
        self.pt_dtype = dtype
        self.ms_dtype_attr = ms_dtype_attr
        self.pt_forward_out = None
        self.grad_output_np = None

    def forward_pytorch_impl(self, x):
        """Get PyTorch forward output."""
        kwargs = {}
        if self.pt_dtype is not None:
            kwargs['dtype'] = self.pt_dtype
        if self.dim is not None:
            self.pt_forward_out = torch.prod(x, self.dim, self.keepdim, **kwargs)
        else:
            self.pt_forward_out = torch.prod(x, **kwargs)
        return self.pt_forward_out

    def grad_pytorch_impl(self, x):
        """Get PyTorch backward gradient."""
        x = x.detach().requires_grad_(True)
        out = self.forward_pytorch_impl(x)

        # Handle bfloat16 to numpy conversion limitation in PyTorch
        out_np = out.detach().float().numpy() if out.dtype == torch.bfloat16 else out.detach().numpy()

        if out.shape == ():
            tmp = np.random.randn(1)
            self.grad_output_np = np.array(tmp[0], out_np.dtype)
        else:
            tmp = np.random.randn(*list(out.shape))
            self.grad_output_np = np.array(tmp, out_np.dtype)

        grad_output_pt = torch.tensor(self.grad_output_np, dtype=out.dtype)

        out.backward(grad_output_pt)
        return x.grad

    def forward_mindspore_impl(self, x):
        """Get MindSpore forward output."""
        net = MSNet(dim=self.dim, keepdim=self.keepdim, dtype=self.ms_dtype_attr)
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        out = net(x)
        return out

    def grad_mindspore_impl(self, x):
        """Get MindSpore backward gradient."""
        net = MSNet(dim=self.dim, keepdim=self.keepdim, dtype=self.ms_dtype_attr)
        # Use float32 numpy array to initialize ms.tensor if bfloat16
        if x.dtype == ms.bfloat16:
            grad_output_ms = ms.tensor(self.grad_output_np, dtype=ms.bfloat16)
        else:
            grad_output_ms = ms.tensor(self.grad_output_np)

        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")
        grad = grad_net(x, grad_output_ms)
        return grad[0]


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_prod_standard(mode):
    """
    Feature: Standard forward and backward functionality test (dim=None)
    Description: Test basic functionality of mint.prod
    Expectation: Expect correct results
    """
    dtype = np.float32
    np_x = generate_random_input((2, 3, 4), dtype)
    ms_x = ms.tensor(np_x)
    pt_x = torch.tensor(np_x)

    test_module = ProdFactory()
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_module.forward_pytorch_impl(pt_x)
    ms_output = test_module.forward_mindspore_impl(ms_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x)
        ms_grad = test_module.grad_mindspore_impl(ms_x)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dim', [None, 1])
def test_prod_dtype_parameter(mode, dim):
    """
    Feature: Dtype argument test
    Description: Test mint.prod with explicit dtype parameter
    Expectation: Expect correct dtype-casted forward and backward results
    """
    np_x = generate_random_input((2, 3, 4), np.float32)
    ms_x = ms.tensor(np_x)
    pt_x = torch.tensor(np_x)

    test_module = ProdFactory(dim=dim, dtype=torch.float64, ms_dtype_attr=ms.float64)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_module.forward_pytorch_impl(pt_x)
    ms_output = test_module.forward_mindspore_impl(ms_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    expect_grad = test_module.grad_pytorch_impl(pt_x)
    ms_grad = test_module.grad_mindspore_impl(ms_x)
    allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dim', [0, 1, 2, -1, -2])
@pytest.mark.parametrize('keepdim', [True, False])
def test_prod_dim_keepdim(mode, dim, keepdim):
    """
    Feature: prod with different dim and keepdim
    Description: Test mint.prod on various dimensions and keepdim values
    Expectation: Expect correct results
    """
    dtype = np.float32
    np_x = generate_random_input((2, 3, 4), dtype)
    ms_x = ms.tensor(np_x)
    pt_x = torch.tensor(np_x)

    test_module = ProdFactory(dim=dim, keepdim=keepdim)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_module.forward_pytorch_impl(pt_x)
    ms_output = test_module.forward_mindspore_impl(ms_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x)
        ms_grad = test_module.grad_mindspore_impl(ms_x)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int8, np.int16,
                                   np.int32, np.int64, np.uint8, np.bool_])
def test_prod_all_dtypes(mode, dtype):
    """
    Feature: All data types test
    Description: Test mint.prod handling of all supported data types
    Expectation: Expect correct results
    """
    np_x = generate_random_input((2, 3), dtype)
    if dtype == np.bool_:
        np_x = np.random.choice([True, False], (2, 3))
    ms_x = ms.tensor(np_x)
    pt_x = torch.tensor(np_x)

    test_module = ProdFactory(dim=0)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_module.forward_pytorch_impl(pt_x)
    ms_output = test_module.forward_mindspore_impl(ms_x)

    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x)
        ms_grad = test_module.grad_mindspore_impl(ms_x)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_prod_bf16(mode):
    """
    Feature: bf16 dtype support for prod operator
    Description: Test mint.prod with bf16 dtype
    Expectation: results match PyTorch implementation
    """
    np_x = generate_random_input((2, 3), np.float32)
    ms_x = ms.tensor(np_x, dtype=ms.bfloat16)
    pt_x = torch.tensor(np_x, dtype=torch.bfloat16)
    test_module = ProdFactory(dim=0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_module.forward_pytorch_impl(pt_x).float()
    ms_output = test_module.forward_mindspore_impl(ms_x).astype(ms.float32)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    expect_grad = test_module.grad_pytorch_impl(pt_x).float()
    ms_grad = test_module.grad_mindspore_impl(ms_x).astype(ms.float32)
    allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_prod_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for prod operator
    Description: test prod with dynamic dimensions and optional dynamic rank inputs
    Expectation: forward and backward results and shape match torch
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    base_shapes = [
        (None, 3),
        (5, None),
        (None, None),
        (2, None, 4)
    ]
    if has_dynamic_rank:
        base_shapes.extend([(None,), (3, None, None, 2)])

    for dynamic_shape in base_shapes:
        concrete_shape = []
        for dim in dynamic_shape:
            concrete_shape.append(np.random.randint(1, 11) if dim is None else dim)
        concrete_shape = tuple(concrete_shape)

        np_x = generate_random_input(concrete_shape, np.float32)
        ms_x = ms.tensor(np_x)
        pt_x = torch.tensor(np_x)

        dim = None if np.random.rand() < 0.5 else np.random.randint(-len(concrete_shape), len(concrete_shape))
        test_module = ProdFactory(dim=dim)

        expect = test_module.forward_pytorch_impl(pt_x)
        ms_output = test_module.forward_mindspore_impl(ms_x)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
        assert ms_output.shape == expect.shape

        expect_grad = test_module.grad_pytorch_impl(pt_x)
        ms_grad = test_module.grad_mindspore_impl(ms_x)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)
        assert ms_grad.shape == ms_x.shape


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_prod_0d_to_8d(mode):
    """
    Feature: 0D-8D tensor test
    Description: Test mint.prod handling of 0D to 8D tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [
        (),
        (3,),
        (2, 3),
        (2, 3, 4),
        (2, 2, 2, 2),
        (2, 2, 2, 2, 2),
        (2, 2, 2, 2, 2, 2),
        (2, 2, 2, 2, 2, 2, 2),
        (2, 2, 2, 2, 2, 2, 2, 2)
    ]

    for shape in shapes:
        np_x = generate_random_input(shape, dtype)
        ms_x = ms.tensor(np_x)
        pt_x = torch.tensor(np_x)
        test_module = ProdFactory()
        expect = test_module.forward_pytorch_impl(pt_x)
        ms_output = test_module.forward_mindspore_impl(ms_x)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

        expect_grad = test_module.grad_pytorch_impl(pt_x)
        ms_grad = test_module.grad_mindspore_impl(ms_x)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_prod_non_contiguous(mode):
    """
    Feature: Non-contiguous tensor test
    Description: Test mint.prod handling of non-contiguous inputs using mint.transpose
    Expectation: Expect correct results
    """
    dtype = np.float32
    np_x = generate_random_input((3, 4), dtype)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_x = mint.transpose(ms.tensor(np_x), 0, 1)
    pt_x = torch.transpose(torch.tensor(np_x), 0, 1)
    assert not pt_x.is_contiguous()
    assert not ms_x.is_contiguous()

    test_module = ProdFactory(dim=0)
    expect = test_module.forward_pytorch_impl(pt_x)
    ms_output = test_module.forward_mindspore_impl(ms_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    expect_grad = test_module.grad_pytorch_impl(pt_x)
    ms_grad = test_module.grad_mindspore_impl(ms_x)
    allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_prod_empty_tensor(mode):
    """
    Feature: Empty tensor test
    Description: Test mint.prod handling of empty tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    np_x = generate_random_input((0, 3, 4), dtype)
    ms_x = ms.tensor(np_x)
    pt_x = torch.tensor(np_x)

    test_module = ProdFactory(dim=1)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_module.forward_pytorch_impl(pt_x)
    ms_output = test_module.forward_mindspore_impl(ms_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    expect_grad = test_module.grad_pytorch_impl(pt_x)
    ms_grad = test_module.grad_mindspore_impl(ms_x)
    allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_prod_nan_inf(mode):
    """
    Feature: NaN and Inf test
    Description: Test mint.prod handling of NaN and Inf values
    Expectation: Expect correct results
    """
    np_x = np.array([[1.0, np.nan], [np.inf, 4.0], [-np.inf, 2.0]], dtype=np.float32)
    ms_x = ms.tensor(np_x)
    pt_x = torch.tensor(np_x)

    test_module = ProdFactory(dim=0)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_module.forward_pytorch_impl(pt_x)
    ms_output = test_module.forward_mindspore_impl(ms_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    expect_grad = test_module.grad_pytorch_impl(pt_x)
    ms_grad = test_module.grad_mindspore_impl(ms_x)
    allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_prod_input_range(mode):
    """
    Feature: Input range test
    Description: Test mint.prod with extremely large and small values
    Expectation: Expect correct results
    """
    np_x = np.array([[1e30, 1e20], [1e-30, 1e-20]], dtype=np.float32)
    ms_x = ms.tensor(np_x)
    pt_x = torch.tensor(np_x)

    test_module = ProdFactory(dim=1)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_module.forward_pytorch_impl(pt_x)
    ms_output = test_module.forward_mindspore_impl(ms_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    expect_grad = test_module.grad_pytorch_impl(pt_x)
    ms_grad = test_module.grad_mindspore_impl(ms_x)
    allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_prod_vmap_support(mode, batch_size):
    """
    Feature: Vmap support test
    Description: Test mint.prod support for vmap using different batch sizes
    Expectation: Expect correct results
    """
    dtype = np.float32
    np_x = generate_random_input((batch_size, 3, 4), dtype)
    ms_x = ms.tensor(np_x)
    pt_x = torch.tensor(np_x)
    test_module = ProdFactory(dim=1)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_module.forward_pytorch_impl(pt_x)
    ms_output = test_module.forward_mindspore_impl(ms_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x)
        ms_grad = test_module.grad_mindspore_impl(ms_x)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)
