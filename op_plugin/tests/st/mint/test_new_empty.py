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
""" new_empty op test case """
# Note: new_empty operator does not require backward testing because:
# 1. It creates an uninitialized tensor with no meaningful values
# 2. The gradient computation for an uninitialized tensor is not meaningful
# 3. The operator itself does not perform any computation that requires gradients
import pytest
import numpy as np
import torch

import mindspore as ms
from mindspore import jit, mint, vmap
from tests.utils.mark_utils import arg_mark


np.random.seed(42)


def _run_ms_forward(mode, input_tensor, size):
    """mindspore new_empty forward"""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        return input_tensor.new_empty(size)

    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    @jit(backend="ms_backend", jit_level="O0")
    def fn(inp, sz):
        return inp.new_empty(sz)

    return fn(input_tensor, size)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_empty_basic(mode):
    """
    Feature: basic functionality of new_empty operator.
    Description: test new_empty with basic 2D size input.
    Expectation: expect correct result.
    """
    size = (2, 3, 4)
    input_tensor = torch.ones((), dtype=torch.float32)
    expect = input_tensor.new_empty(size)

    ms_input = ms.Tensor(1.0, dtype=ms.float32)
    output = _run_ms_forward(mode, ms_input, size)

    assert output.shape == expect.shape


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
def test_new_empty_dimensions(mode, size):
    """
    Feature: dimension coverage for new_empty operator.
    Description: test new_empty with 0D to 8D output sizes.
    Expectation: results match PyTorch implementation.
    """
    input_tensor = torch.ones((), dtype=torch.float32)
    expect = input_tensor.new_empty(size)

    ms_input = ms.Tensor(1.0, dtype=ms.float32)
    output = _run_ms_forward(mode, ms_input, size)

    assert output.shape == expect.shape


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_empty_empty_sizes(mode):
    """
    Feature: empty tensor support for new_empty operator.
    Description: test new_empty with empty sizes (zero dimension).
    Expectation: results match PyTorch implementation.
    """
    sizes = [(0,), (2, 0), (0, 3, 4)]
    ms_input = ms.Tensor(1.0, dtype=ms.float32)

    for size in sizes:
        input_tensor = torch.ones((), dtype=torch.float32)
        expect = input_tensor.new_empty(size)
        output = _run_ms_forward(mode, ms_input, size)
        assert output.shape == expect.shape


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
def test_new_empty_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for new_empty operator.
    Description: test new_empty with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype, torch_dtype = dtype
    size = (2, 3, 4)
    input_tensor = torch.ones((), dtype=torch_dtype)
    expect = input_tensor.new_empty(size)

    ms_input = ms.Tensor(1.0, dtype=ms_dtype)
    output = _run_ms_forward(mode, ms_input, size)

    assert output.shape == expect.shape


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_empty_non_contiguous(mode):
    """
    Feature: non-contiguous input support for new_empty operator.
    Description: test new_empty with non-contiguous input tensor.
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

    expect = pt_x.new_empty(size)
    output = _run_ms_forward(mode, ms_x, size)

    assert output.shape == expect.shape


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_new_empty_vmap(mode, batch_size):
    """
    Feature: vmap support with various batch sizes for new_empty operator.
    Description: test new_empty with vmap over batch dimension.
    Expectation: results match PyTorch implementation.
    """
    size = (2, 3, 4)

    # Create batch of scalar inputs
    ms_inputs = ms.Tensor(np.array([1.0] * batch_size), dtype=ms.float32)

    def new_empty_fn(scalar_input, sz):
        return scalar_input.new_empty(sz)

    # MindSpore mode setup
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        vfn = vmap(new_empty_fn, in_axes=(0, None), out_axes=0)
        ms_outputs = vfn(ms_inputs, size)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        vfn = vmap(new_empty_fn, in_axes=(0, None), out_axes=0)
        jfn = jit(vfn, backend="ms_backend", jit_level="O0")
        ms_outputs = jfn(ms_inputs, size)

    assert ms_outputs.shape == (batch_size,) + size


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_empty_dynamic_shape(mode):
    """
    Feature: dynamic shape support for new_empty operator.
    Description:
        - KBK: compile once with dynamic size and run with different sizes.
        - pynative: run with different sizes in eager mode.
    Expectation: results match PyTorch implementation.
    """
    if mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

        def fn(scalar_input, sz):
            return scalar_input.new_empty(sz)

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
            return inp.new_empty(sz)

    for size in [(2, 3), (4, 5, 6), (7,)]:
        torch_input = torch.ones((), dtype=torch.float32)
        expect = torch_input.new_empty(size)

        ms_input = ms.Tensor(1.0, dtype=ms.float32)
        output = ms_forward(ms_input, size)

        assert output.shape == expect.shape


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_empty_scalar_input(mode):
    """
    Feature: scalar input tensor support for new_empty operator.
    Description: test new_empty with scalar (0D) input tensor.
    Expectation: results match PyTorch implementation.
    """
    sizes = [(3, 4), (5,)]

    ms_input = ms.Tensor(1.0, dtype=ms.float32)

    for size in sizes:
        input_tensor = torch.ones((), dtype=torch.float32)
        expect = input_tensor.new_empty(size)
        output = _run_ms_forward(mode, ms_input, size)
        assert output.shape == expect.shape


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_new_empty_large_size(mode):
    """
    Feature: large size support for new_empty operator.
    Description: test new_empty with large tensor sizes.
    Expectation: results match PyTorch implementation.
    """
    sizes = [(100, 100), (10, 20, 30)]

    ms_input = ms.Tensor(1.0, dtype=ms.float32)

    for size in sizes:
        input_tensor = torch.ones((), dtype=torch.float32)
        expect = input_tensor.new_empty(size)
        output = _run_ms_forward(mode, ms_input, size)
        assert output.shape == expect.shape
