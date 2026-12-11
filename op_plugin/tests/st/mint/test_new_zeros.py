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
""" new_zeros op test case """
import pytest
import numpy as np
import torch

import mindspore as ms
from mindspore import mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def _run_ms_forward(mode, input_tensor, size):
    """mindspore new_zeros forward"""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        return input_tensor.new_zeros(size)

    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    @jit(backend="ms_backend", jit_level="O0")
    def fn(inp, sz):
        return inp.new_zeros(sz)

    return fn(input_tensor, size)


def _torch_forward(size, torch_dtype):
    """torch forward"""
    input_tensor = torch.ones((), dtype=torch_dtype)
    return input_tensor.new_zeros(size)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_zeros_basic(mode):
    """
    Feature: basic functionality of new_zeros operator.
    Description: test new_zeros with basic 2D size input and float dtype.
    Expectation: results match PyTorch implementation.
    """
    size = (2, 3, 4)

    torch_dtype = torch.float32
    expect = _torch_forward(size, torch_dtype)

    ms_input = ms.Tensor(1.0, dtype=ms.float32)
    output = _run_ms_forward(mode, ms_input, size)

    assert output.shape == expect.shape
    assert output.dtype == ms.float32
    assert np.all(output.asnumpy() == 0.0)
    allclose_nparray(expect.numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("size", [
    (),  # 0D
    (1,),  # 1D
    (2, 3),  # 2D
    (2, 3, 4),  # 3D
    (2, 2, 3, 4),  # 4D
    (2, 2, 2, 3, 4),  # 5D
    (2, 1, 2, 2, 3, 4),  # 6D
    (1, 2, 1, 2, 2, 3, 4),  # 7D
    (2, 1, 2, 1, 2, 2, 3, 4),  # 8D
])
def test_new_zeros_dimensions(mode, size):
    """
    Feature: dimension coverage for new_zeros operator.
    Description: test new_zeros with 0D to 8D output sizes.
    Expectation: results match PyTorch implementation.
    """
    torch_dtype = torch.float32

    expect = _torch_forward(size, torch_dtype)

    ms_input = ms.Tensor(1.0, dtype=ms.float32)
    output = _run_ms_forward(mode, ms_input, size)

    assert output.shape == expect.shape
    assert np.all(output.asnumpy() == 0.0)
    allclose_nparray(expect.numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_zeros_empty_sizes(mode):
    """
    Feature: empty tensor support for new_zeros operator.
    Description: test new_zeros with empty sizes (zero dimension).
    Expectation: results match PyTorch implementation.
    """
    sizes = [(0,), (2, 0), (0, 3, 4)]
    ms_input = ms.Tensor(1.0, dtype=ms.float32)

    for size in sizes:
        expect = _torch_forward(size, torch.float32)
        output = _run_ms_forward(mode, ms_input, size)

        assert output.shape == expect.shape
        assert output.asnumpy().size == 0 or np.all(output.asnumpy() == 0.0)
        allclose_nparray(expect.numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [
    (ms.float16, torch.float16),
    (ms.float32, torch.float32),
    (ms.float64, torch.float64),
    (ms.int8, torch.int8),
    (ms.int16, torch.int16),
    (ms.int32, torch.int32),
    (ms.int64, torch.int64),
    (ms.uint8, torch.uint8),
    (ms.bool_, torch.bool),
])
def test_new_zeros_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for new_zeros operator.
    Description: test new_zeros with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype, torch_dtype = dtype
    size = (2, 3, 4)

    expect = _torch_forward(size, torch_dtype)

    ms_input = ms.Tensor(1.0, dtype=ms_dtype)
    output = _run_ms_forward(mode, ms_input, size)

    assert output.shape == expect.shape
    assert output.dtype == ms_dtype
    allclose_nparray(expect.numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [
    (ms.complex64, torch.complex64),
    (ms.complex128, torch.complex128),
])
def test_new_zeros_complex_dtype(mode, dtype):
    """
    Feature: complex dtype support for new_zeros operator.
    Description: test new_zeros with complex64 and complex128 dtypes.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype, torch_dtype = dtype
    size = (2, 3, 4)

    expect = _torch_forward(size, torch_dtype)

    ms_input = ms.Tensor(1.0 + 0.0j, dtype=ms_dtype)
    output = _run_ms_forward(mode, ms_input, size)

    assert output.shape == expect.shape
    assert output.dtype == ms_dtype
    allclose_nparray(expect.numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_zeros_non_contiguous(mode):
    """
    Feature: non-contiguous input support for new_zeros operator.
    Description: test new_zeros with non-contiguous input tensor.
    Expectation: results match PyTorch implementation.
    """
    size = (2, 3, 4)

    x = np.random.randn(3, 2, 4).astype(np.float32)

    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    expect = pt_x.new_zeros(size)
    output = _run_ms_forward(mode, ms_x, size)

    assert output.shape == expect.shape
    allclose_nparray(expect.numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_new_zeros_vmap_batch_sizes(mode, batch_size):
    """
    Feature: vmap support with various batch sizes for new_zeros operator.
    Description:
        - vmap over batch dimension: (B,) -> (B, *size)
        - Verify forward outputs match PyTorch reference vmap.
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(7)
    size = (2, 3, 4)

    # -------------------------
    # MindSpore mode setup
    # -------------------------
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # (B,) scalar inputs: only provides dtype/device "context" for new_zeros
    ms_x = ms.Tensor(np.ones((batch_size,), dtype=np.float32), dtype=ms.float32)

    def new_zeros_single(x_single):
        # x_single: scalar tensor ()
        return x_single.new_zeros(size)

    new_zeros_forward = new_zeros_single if mode == "pynative" else jit(
        new_zeros_single, backend="ms_backend", jit_level="O0"
    )

    vfn = ms.vmap(new_zeros_forward, in_axes=0, out_axes=0)
    ms_y = vfn(ms_x)

    assert ms_y.shape == (batch_size,) + size
    assert ms_y.dtype == ms.float32

    pt_x = torch.ones((batch_size,), dtype=torch.float32)

    def pt_new_zeros_single(x_single):
        return x_single.new_zeros(size)

    pt_vfn = torch.vmap(pt_new_zeros_single, in_dims=0, out_dims=0)
    pt_y = pt_vfn(pt_x)

    allclose_nparray(pt_y.detach().cpu().numpy(), ms_y.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_zeros_dynamic_shape(mode):
    """
    Feature: dynamic shape support for new_zeros operator.
    Description:
        - KBK: compile once with dynamic size and run with different sizes.
        - pynative: run with different sizes in eager mode.
    Expectation: results match PyTorch implementation.
    """
    if mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

        def fn(scalar_input, sz):
            return scalar_input.new_zeros(sz)

        dyn_fn = jit(
            fn,
            backend="ms_backend",
            jit_level="O0",
            input_signature=(
                ms.Tensor(shape=[], dtype=ms.float32),
                ms.Tensor(shape=[None], dtype=ms.int64),
            ),
        )
        ms_forward = dyn_fn
    else:
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

        def ms_forward(inp, sz):
            return inp.new_zeros(sz)

    for size in [(2, 3), (4, 5, 6), (7,)]:
        expect = _torch_forward(size, torch.float32)

        ms_input = ms.Tensor(1.0, dtype=ms.float32)
        output = ms_forward(ms_input, size)

        assert output.shape == expect.shape
        allclose_nparray(expect.numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_zeros_scalar_input(mode):
    """
    Feature: scalar input tensor support for new_zeros operator.
    Description: test new_zeros with scalar (0D) input tensor.
    Expectation: results match PyTorch implementation.
    """
    sizes = [(3, 4), (5,)]

    ms_input = ms.Tensor(1.0, dtype=ms.float32)

    for size in sizes:
        expect = _torch_forward(size, torch.float32)
        output = _run_ms_forward(mode, ms_input, size)

        assert output.shape == expect.shape
        allclose_nparray(expect.numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_zeros_large_size(mode):
    """
    Feature: large size support for new_zeros operator.
    Description: test new_zeros with large tensor sizes.
    Expectation: results match PyTorch implementation.
    """
    sizes = [(100, 100), (10, 20, 30)]

    ms_input = ms.Tensor(1.0, dtype=ms.float32)

    for size in sizes:
        expect = _torch_forward(size, torch.float32)
        output = _run_ms_forward(mode, ms_input, size)

        assert output.shape == expect.shape
        allclose_nparray(expect.numpy(), output.asnumpy())
