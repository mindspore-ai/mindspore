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
""" new_full op test case """
import pytest
import numpy as np
import torch

import mindspore as ms
from mindspore import mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def _run_ms_forward(mode, input_tensor, size, fill_value):
    """mindspore new_full forward"""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        return input_tensor.new_full(size, fill_value)

    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    @jit(backend="ms_backend", jit_level="O0")
    def fn(inp, sz, val):
        return inp.new_full(sz, val)

    return fn(input_tensor, size, fill_value)


def _torch_forward(size, fill_value, torch_dtype):
    """torch forward"""
    input_tensor = torch.ones((), dtype=torch_dtype)
    return input_tensor.new_full(size, fill_value)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_full_basic(mode):
    """
    Feature: basic functionality of new_full operator.
    Description: test new_full with basic 2D size input and float fill_value.
    Expectation: results match PyTorch implementation.
    """
    size = (2, 3, 4)
    fill_value = 3.141592

    torch_dtype = torch.float32
    expect = _torch_forward(size, fill_value, torch_dtype)

    ms_input = ms.Tensor(1.0, dtype=ms.float32)
    output = _run_ms_forward(mode, ms_input, size, fill_value)

    assert output.shape == expect.shape
    assert output.dtype == ms.float32
    allclose_nparray(expect.numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("fill_value", [
    0.0,
    1.0,
    -1.0,
    100.0,
    -100.0,
    0.5,
])
def test_new_full_fill_values(mode, fill_value):
    """
    Feature: fill_value coverage for new_full operator.
    Description: test new_full with various fill values.
    Expectation: results match PyTorch implementation.
    """
    size = (2, 3, 4)
    torch_dtype = torch.float32

    expect = _torch_forward(size, fill_value, torch_dtype)

    ms_input = ms.Tensor(1.0, dtype=ms.float32)
    output = _run_ms_forward(mode, ms_input, size, fill_value)

    assert output.shape == expect.shape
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
def test_new_full_dimensions(mode, size):
    """
    Feature: dimension coverage for new_full operator.
    Description: test new_full with 0D to 8D output sizes.
    Expectation: results match PyTorch implementation.
    """
    fill_value = 5.0
    torch_dtype = torch.float32

    expect = _torch_forward(size, fill_value, torch_dtype)

    ms_input = ms.Tensor(1.0, dtype=ms.float32)
    output = _run_ms_forward(mode, ms_input, size, fill_value)

    assert output.shape == expect.shape
    allclose_nparray(expect.numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_full_empty_sizes(mode):
    """
    Feature: empty tensor support for new_full operator.
    Description: test new_full with empty sizes (zero dimension).
    Expectation: results match PyTorch implementation.
    """
    fill_value = 7.0
    sizes = [(0,), (2, 0), (0, 3, 4)]
    ms_input = ms.Tensor(1.0, dtype=ms.float32)

    for size in sizes:
        expect = _torch_forward(size, fill_value, torch.float32)
        output = _run_ms_forward(mode, ms_input, size, fill_value)

        assert output.shape == expect.shape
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
def test_new_full_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for new_full operator.
    Description: test new_full with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype, torch_dtype = dtype
    size = (2, 3, 4)

    if ms_dtype == ms.bool_:
        fill_value = True
    elif ms_dtype in [ms.int8, ms.int16, ms.int32, ms.int64, ms.uint8]:
        fill_value = 42
    else:
        fill_value = 3.141592

    expect = _torch_forward(size, fill_value, torch_dtype)

    ms_input = ms.Tensor(1.0, dtype=ms_dtype)
    output = _run_ms_forward(mode, ms_input, size, fill_value)

    assert output.shape == expect.shape
    assert output.dtype == ms_dtype
    if ms_dtype == ms.float64:
        allclose_nparray(expect.numpy(), output.asnumpy(), rtol=1e-6)
    else:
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
def test_new_full_complex_dtype(mode, dtype):
    """
    Feature: complex dtype support for new_full operator.
    Description: test new_full with complex64 and complex128 dtypes.
    Expectation: results match PyTorch implementation.
    """
    pytest.skip("new_full does not support complex")

    ms_dtype, torch_dtype = dtype
    size = (2, 3)
    fill_value = 2.0 + 3.0j

    expect = _torch_forward(size, fill_value, torch_dtype)

    ms_input = ms.Tensor(1.0 + 0.0j, dtype=ms_dtype)
    output = _run_ms_forward(mode, ms_input, size, fill_value)

    assert output.shape == expect.shape
    assert output.dtype == ms_dtype


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_full_non_contiguous(mode):
    """
    Feature: non-contiguous input support for new_full operator.
    Description: test new_full with non-contiguous input tensor.
    Expectation: results match PyTorch implementation.
    """
    size = (2, 3, 4)
    fill_value = 2.71828

    x = np.random.randn(3, 2, 4).astype(np.float32)

    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    expect = pt_x.new_full(size, fill_value)
    output = _run_ms_forward(mode, ms_x, size, fill_value)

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
def test_new_full_vmap_batch_sizes(mode, batch_size):
    """
    Feature: vmap support with various batch sizes for new_full operator.
    Description:
        - vmap over batch dimension: (B,) -> (B, *size)
        - Verify forward outputs match PyTorch reference vmap.
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(7)
    size = (2, 3, 4)
    fill_value = 9.99

    # -------------------------
    # MindSpore mode setup
    # -------------------------
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # (B,) scalar inputs: only provides dtype/device "context" for new_full
    ms_x = ms.Tensor(np.ones((batch_size,), dtype=np.float32), dtype=ms.float32)

    def new_full_single(x_single):
        # x_single: scalar tensor ()
        return x_single.new_full(size, fill_value)

    new_full_forward = new_full_single if mode == "pynative" else jit(
        new_full_single, backend="ms_backend", jit_level="O0"
    )

    vfn = ms.vmap(new_full_forward, in_axes=0, out_axes=0)
    ms_y = vfn(ms_x)

    assert ms_y.shape == (batch_size,) + size
    assert ms_y.dtype == ms.float32

    pt_x = torch.ones((batch_size,), dtype=torch.float32)

    def pt_new_full_single(x_single):
        return x_single.new_full(size, fill_value)

    pt_vfn = torch.vmap(pt_new_full_single, in_dims=0, out_dims=0)
    pt_y = pt_vfn(pt_x)

    allclose_nparray(pt_y.detach().cpu().numpy(), ms_y.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_full_dynamic_shape(mode):
    """
    Feature: dynamic shape support for new_full operator.
    Description:
        - KBK: compile once with dynamic size and run with different sizes.
        - pynative: run with different sizes in eager mode.
    Expectation: results match PyTorch implementation.
    """
    fill_value = 6.66

    if mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

        def fn(scalar_input, sz, val):
            return scalar_input.new_full(sz, val)

        dyn_fn = jit(
            fn,
            backend="ms_backend",
            jit_level="O0",
            input_signature=(
                ms.Tensor(shape=[], dtype=ms.float32),
                ms.Tensor(shape=[None], dtype=ms.int64),
                ms.Tensor(shape=[], dtype=ms.float32),
            ),
        )
        ms_forward = dyn_fn
    else:
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

        def ms_forward(inp, sz, val):
            return inp.new_full(sz, val)

    for size in [(2, 3), (4, 5, 6), (7,)]:
        expect = _torch_forward(size, fill_value, torch.float32)

        ms_input = ms.Tensor(1.0, dtype=ms.float32)
        output = ms_forward(ms_input, size, fill_value)

        assert output.shape == expect.shape
        allclose_nparray(expect.numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_full_scalar_input(mode):
    """
    Feature: scalar input tensor support for new_full operator.
    Description: test new_full with scalar (0D) input tensor.
    Expectation: results match PyTorch implementation.
    """
    fill_value = 8.0
    sizes = [(3, 4), (5,)]

    ms_input = ms.Tensor(1.0, dtype=ms.float32)

    for size in sizes:
        expect = _torch_forward(size, fill_value, torch.float32)
        output = _run_ms_forward(mode, ms_input, size, fill_value)

        assert output.shape == expect.shape
        allclose_nparray(expect.numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_full_large_size(mode):
    """
    Feature: large size support for new_full operator.
    Description: test new_full with large tensor sizes.
    Expectation: results match PyTorch implementation.
    """
    fill_value = 1.5
    sizes = [(100, 100), (10, 20, 30)]

    ms_input = ms.Tensor(1.0, dtype=ms.float32)

    for size in sizes:
        expect = _torch_forward(size, fill_value, torch.float32)
        output = _run_ms_forward(mode, ms_input, size, fill_value)

        assert output.shape == expect.shape
        allclose_nparray(expect.numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_full_int_fill_values(mode):
    """
    Feature: integer fill_value support for new_full operator.
    Description: test new_full with integer fill values for int dtypes.
    Expectation: results match PyTorch implementation.
    """
    size = (2, 3, 4)

    for fill_value in [0, 1, -1, 100, -100]:
        expect = _torch_forward(size, fill_value, torch.int32)

        ms_input = ms.Tensor(1, dtype=ms.int32)
        output = _run_ms_forward(mode, ms_input, size, fill_value)

        assert output.shape == expect.shape
        allclose_nparray(expect.numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_full_bool_fill_values(mode):
    """
    Feature: boolean fill_value support for new_full operator.
    Description: test new_full with boolean fill values.
    Expectation: results match PyTorch implementation.
    """
    size = (2, 3, 4)

    for fill_value in [True, False]:
        expect = _torch_forward(size, fill_value, torch.bool)
        ms_input = ms.Tensor(True, dtype=ms.bool_)
        output = _run_ms_forward(mode, ms_input, size, fill_value)

        assert output.shape == expect.shape
        assert output.dtype == ms.bool_
        allclose_nparray(expect.numpy(), output.asnumpy())
