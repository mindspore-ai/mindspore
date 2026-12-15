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
"""rsqrt op test case."""

import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import jit, mint, ops, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray

np.random.seed(0)


def set_mode(mode):
    """Set MindSpore execution mode for rsqrt tests."""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def to_numpy(torch_tensor):
    """Convert PyTorch tensor to NumPy array, casting bfloat16 to float32 for compare."""
    if torch_tensor.dtype == torch.bfloat16:
        return torch_tensor.detach().to(torch.float32).cpu().numpy()
    return torch_tensor.detach().cpu().numpy()


def rsqrt_forward_func(x):
    """MindSpore rsqrt forward function."""
    return mint.rsqrt(x)


def rsqrt_backward_func(x):
    """MindSpore rsqrt backward function with respect to the input tensor."""
    return ops.grad(rsqrt_forward_func, (0,))(x)


KBK_RSQRT_FORWARD = jit(rsqrt_forward_func, backend="ms_backend", jit_level="O0")
KBK_RSQRT_BACKWARD = jit(rsqrt_backward_func, backend="ms_backend", jit_level="O0")


def rsqrt_forward(mode, x):
    """Run rsqrt forward in pynative or KBK mode."""
    if mode == "pynative":
        return rsqrt_forward_func(x)
    return KBK_RSQRT_FORWARD(x)


def rsqrt_backward(mode, x):
    """Run rsqrt backward in pynative or KBK mode."""
    if mode == "pynative":
        return rsqrt_backward_func(x)
    return KBK_RSQRT_BACKWARD(x)


def torch_dtype_from_numpy(dtype):
    """Map NumPy dtype to the corresponding PyTorch dtype."""
    dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.complex64: torch.complex64,
        np.complex128: torch.complex128,
    }
    return dtype_map[dtype]


def make_positive_input(shape, dtype, low=0.1, high=10.0):
    """Generate positive input data valid for rsqrt under the target dtype."""
    if np.issubdtype(dtype, np.complexfloating):
        real = np.random.uniform(low, high, shape).astype(np.float32)
        imag = np.random.uniform(low, high, shape).astype(np.float32)
        return (real + 1j * imag).astype(dtype)
    if np.issubdtype(dtype, np.unsignedinteger):
        return np.random.randint(1, 10, size=shape).astype(dtype)
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(1, 10, size=shape).astype(dtype)
    return np.random.uniform(low, high, shape).astype(dtype)


def assert_forward_backward(mode, x, dtype, need_backward):
    """Compare MindSpore rsqrt forward/backward results against PyTorch."""
    ms_x = ms.Tensor(x)
    torch_x = torch.tensor(x, dtype=torch_dtype_from_numpy(dtype), requires_grad=need_backward)

    torch_out = torch.rsqrt(torch_x)
    ms_out = rsqrt_forward(mode, ms_x)
    ms_out_np = ms_out.float().asnumpy() if ms_out.dtype == ms.bfloat16 else ms_out.asnumpy()
    allclose_nparray(to_numpy(torch_out), ms_out_np, rtol=0, atol=0, equal_nan=True)

    if need_backward:
        torch_out.backward(torch.ones_like(torch_out))
        ms_grad = rsqrt_backward(mode, ms_x)
        ms_grad_np = ms_grad.float().asnumpy() if ms_grad.dtype == ms.bfloat16 else ms_grad.asnumpy()
        allclose_nparray(to_numpy(torch_x.grad), ms_grad_np, rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_rsqrt_forward_backward(mode):
    """
    Feature: rsqrt basic function.
    Description: Test rsqrt forward and backward with float32 input in pynative and KBK modes.
    Expectation: Forward and backward results match PyTorch exactly.
    """
    set_mode(mode)
    x = np.random.uniform(0.1, 10.0, (2, 3, 4)).astype(np.float32)

    ms_x = ms.Tensor(x)
    torch_x = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    torch_out = torch.rsqrt(torch_x)
    torch_out.backward(torch.ones_like(torch_out))

    ms_out = rsqrt_forward(mode, ms_x)
    ms_grad = rsqrt_backward(mode, ms_x)
    allclose_nparray(to_numpy(torch_out), ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(torch_x.grad), ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape",
    [
        (),
        (5,),
        (2, 3),
        (2, 3, 4),
        (2, 2, 3, 4),
        (2, 1, 2, 3, 4),
        (2, 1, 2, 1, 3, 4),
        (1, 2, 1, 2, 1, 3, 4),
        (2, 1, 2, 1, 2, 2, 3, 4),
    ],
)
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_rsqrt_shape_dtype(mode, shape, dtype):
    """
    Feature: rsqrt shape and dtype coverage.
    Description: Test rsqrt on float16, float32 and float64 with input shapes from 0D to 8D.
    Expectation: Forward and backward results match PyTorch exactly.
    """
    set_mode(mode)
    x = make_positive_input(shape, dtype)
    assert_forward_backward(mode, x, dtype, need_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64, np.uint8])
def test_rsqrt_integer_dtype(mode, dtype):
    """
    Feature: rsqrt integer dtype coverage.
    Description: Test rsqrt forward with integer inputs supported by PyTorch CPU.
    Expectation: Forward results match PyTorch exactly.
    """
    set_mode(mode)
    x = make_positive_input((2, 3, 4), dtype)
    assert_forward_backward(mode, x, dtype, need_backward=False)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_rsqrt_complex_dtype(mode, dtype):
    """
    Feature: rsqrt complex dtype coverage.
    Description: Test rsqrt forward and backward with complex64 and complex128 inputs.
    Expectation: Forward and backward results match PyTorch exactly.
    """
    set_mode(mode)
    x = make_positive_input((2, 3, 4), dtype)
    assert_forward_backward(mode, x, dtype, need_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_rsqrt_bfloat16(mode):
    """
    Feature: rsqrt bfloat16 support.
    Description: Test rsqrt forward and backward with bfloat16 input.
    Expectation: Forward and backward results match PyTorch exactly after casting to float32 for compare.
    """
    set_mode(mode)
    x = np.random.uniform(0.1, 10.0, (4, 5)).astype(np.float32)

    ms_x = ms.Tensor(x, dtype=ms.bfloat16)
    torch_x = torch.tensor(x, dtype=torch.bfloat16, requires_grad=True)
    torch_out = torch.rsqrt(torch_x)
    torch_out.backward(torch.ones_like(torch_out))

    ms_out = rsqrt_forward(mode, ms_x)
    ms_grad = rsqrt_backward(mode, ms_x)
    allclose_nparray(to_numpy(torch_out), ms_out.float().asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(torch_x.grad), ms_grad.float().asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "values",
    [
        np.array([1.0e-12, 1.0e-6, 1.0e-3], dtype=np.float32),
        np.array([1.0, 1.0e3, 1.0e6], dtype=np.float32),
    ],
)
def test_rsqrt_value_ranges(mode, values):
    """
    Feature: rsqrt input value range coverage.
    Description: Test rsqrt forward and backward on very small and very large positive values.
    Expectation: Forward and backward results match PyTorch exactly.
    """
    set_mode(mode)
    assert_forward_backward(mode, values, np.float32, need_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_rsqrt_special_empty_non_contiguous_dynamic(mode):
    """
    Feature: rsqrt boundary and layout coverage.
    Description: Test rsqrt with special values, empty tensor, non-contiguous tensor and multiple dynamic input shapes.
    Expectation: Supported forward and backward results match PyTorch exactly.
    """
    set_mode(mode)

    special = np.array([np.inf, 4.0, 1.0, np.nan], dtype=np.float32)
    torch_special = torch.tensor(special, dtype=torch.float32)
    ms_special = ms.Tensor(special)
    allclose_nparray(to_numpy(torch.rsqrt(torch_special)), rsqrt_forward(mode, ms_special).asnumpy(),
                     rtol=0, atol=0, equal_nan=True)
    torch_special_grad_x = torch.tensor([4.0, 1.0], dtype=torch.float32, requires_grad=True)
    ms_special_grad_x = ms.Tensor(np.array([4.0, 1.0], dtype=np.float32))
    torch_special_grad_out = torch.rsqrt(torch_special_grad_x)
    torch_special_grad_out.backward(torch.ones_like(torch_special_grad_out))
    ms_special_grad = rsqrt_backward(mode, ms_special_grad_x)
    allclose_nparray(to_numpy(torch_special_grad_x.grad), ms_special_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)

    empty = np.empty((0, 3), dtype=np.float32)
    torch_empty = torch.tensor(empty, dtype=torch.float32)
    ms_empty = ms.Tensor(empty)
    allclose_nparray(to_numpy(torch.rsqrt(torch_empty)), rsqrt_forward(mode, ms_empty).asnumpy(),
                     rtol=0, atol=0, equal_nan=True)
    ms_empty_grad = rsqrt_backward(mode, ms_empty)
    assert ms_empty_grad.asnumpy().shape == empty.shape

    base = np.random.uniform(0.1, 10.0, (3, 2, 4)).astype(np.float32)
    ms_non_contig = mint.transpose(ms.Tensor(base), 0, 1)
    torch_non_contig_base = torch.tensor(base, dtype=torch.float32, requires_grad=True)
    torch_non_contig = torch_non_contig_base.transpose(0, 1)
    torch_non_contig_out = torch.rsqrt(torch_non_contig)
    allclose_nparray(to_numpy(torch_non_contig_out), rsqrt_forward(mode, ms_non_contig).asnumpy(),
                     rtol=0, atol=0, equal_nan=True)

    torch_non_contig_out.backward(torch.ones_like(torch_non_contig_out))
    torch_non_contig_grad = torch_non_contig_base.grad.transpose(0, 1)
    ms_non_contig_grad = rsqrt_backward(mode, ms_non_contig)
    allclose_nparray(to_numpy(torch_non_contig_grad), ms_non_contig_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)

    for shape in [(2, 3), (4, 1, 2), (1, 2, 3, 4)]:
        x = np.random.uniform(0.1, 10.0, shape).astype(np.float32)
        ms_x = ms.Tensor(x)
        torch_x = torch.tensor(x, dtype=torch.float32, requires_grad=True)
        torch_out = torch.rsqrt(torch_x)
        allclose_nparray(to_numpy(torch_out), rsqrt_forward(mode, ms_x).asnumpy(), rtol=0, atol=0, equal_nan=True)

        torch_out.backward(torch.ones_like(torch_out))
        ms_grad = rsqrt_backward(mode, ms_x)
        allclose_nparray(to_numpy(torch_x.grad), ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_rsqrt_dynamic_shape_rank(mode):
    """
    Feature: rsqrt dynamic shape and rank.
    Description: Test rsqrt forward and backward with dynamic shape and dynamic rank inputs in pynative and KBK modes.
    Expectation: Forward and backward results match PyTorch exactly.
    """
    set_mode(mode)

    class RsqrtNet(ms.nn.Cell):
        def construct(self, x):
            return mint.rsqrt(x)

    net = RsqrtNet()

    dyn_shape_x = ms.Tensor(shape=[None, None], dtype=ms.float32)
    net.set_inputs(dyn_shape_x)
    for shape in [(2, 3), (4, 5)]:
        x = np.random.uniform(0.1, 10.0, shape).astype(np.float32)
        output = net(ms.Tensor(x))
        expect = torch.rsqrt(torch.tensor(x, dtype=torch.float32))
        allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
        output_grad = rsqrt_backward(mode, ms.Tensor(x))
        expect_x = torch.tensor(x, dtype=torch.float32, requires_grad=True)
        expect_out = torch.rsqrt(expect_x)
        expect_out.backward(torch.ones_like(expect_out))
        allclose_nparray(to_numpy(expect_x.grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)

    dyn_rank_x = ms.Tensor(shape=None, dtype=ms.float32)
    net.set_inputs(dyn_rank_x)
    for shape in [(6,), (2, 3, 4)]:
        x = np.random.uniform(0.1, 10.0, shape).astype(np.float32)
        output = net(ms.Tensor(x))
        expect = torch.rsqrt(torch.tensor(x, dtype=torch.float32))
        allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
        output_grad = rsqrt_backward(mode, ms.Tensor(x))
        expect_x = torch.tensor(x, dtype=torch.float32, requires_grad=True)
        expect_out = torch.rsqrt(expect_x)
        expect_out.backward(torch.ones_like(expect_out))
        allclose_nparray(to_numpy(expect_x.grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_rsqrt_vmap(mode, batch_size):
    """
    Feature: rsqrt vmap support.
    Description: Test rsqrt vmap forward and backward with batch sizes 8, 16, 32, 64 and 128.
    Expectation: Forward and backward results match PyTorch exactly.
    """
    set_mode(mode)
    x = np.random.uniform(0.1, 10.0, (batch_size, 3, 4)).astype(np.float32)
    ms_x = ms.Tensor(x)

    def single_forward(t):
        return mint.rsqrt(t)

    single_backward = ops.grad(single_forward, (0,))
    vmap_forward = vmap(single_forward, in_axes=0, out_axes=0)
    vmap_backward = vmap(single_backward, in_axes=0, out_axes=0)
    if mode == "KBK":
        vmap_forward = jit(vmap_forward, backend="ms_backend", jit_level="O0")
        vmap_backward = jit(vmap_backward, backend="ms_backend", jit_level="O0")

    ms_out = vmap_forward(ms_x)
    ms_grad = vmap_backward(ms_x)

    torch_x = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    torch_out = torch.rsqrt(torch_x)
    torch_out.backward(torch.ones_like(torch_out))

    allclose_nparray(to_numpy(torch_out), ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(torch_x.grad), ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
