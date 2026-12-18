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
# pylint: disable=unused-variable
""" isinf op test case """
import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import mint, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_isinf_input(shape, dtype, seed=42):
    """Generate input data for isinf operation"""
    np.random.seed(seed)
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(-100, 100, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64
        )
        imag_part = np.random.uniform(-100, 100, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64
        )
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-100, 100, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values for operator testing."""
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
    if special_type == "all_inf":
        return np.full(shape, np.inf, dtype=dtype)
    if special_type == "all_nan":
        return np.full(shape, np.nan, dtype=dtype)
    if special_type == "mixed":
        x = np.array(
            [
                1.0,
                np.inf,
                -np.inf,
                np.nan,
                0.0,
                np.nan,
                np.inf,
                -1.0,
                2.0,
                -2.0,
                np.nan,
                np.inf,
            ],
            dtype=dtype,
        ).reshape(3, 4)
        return x
    return generate_isinf_input(shape, dtype)


def isinf_forward_func(x):
    """MindSpore forward function wrapper."""
    return mint.isinf(x)


def generate_expect_forward_output(x):
    """Generate expected output using PyTorch."""
    return torch.isinf(x)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_isinf_std(mode):
    """
    Feature: standard forward for isinf operator.
    Description: test isinf with typical parameters.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_isinf_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.tensor(x))

    ms_x = ms.Tensor(x)
    if mode == "pynative":
        output = isinf_forward_func(ms_x)
    else:
        output = jit(isinf_forward_func, backend="ms_backend", jit_level="O0")(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())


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
        (),  # 0D
        (1,),  # 1D
        (2, 3),  # 2D
        (2, 3, 4),  # 3D
        (2, 2, 3, 4),  # 4D
        (2, 2, 2, 3, 4),  # 5D
        (2, 1, 2, 2, 3, 4),  # 6D
        (1, 2, 1, 2, 2, 3, 4),  # 7D
        (2, 1, 2, 1, 2, 2, 3, 4),  # 8D
    ],
)
def test_isinf_dimensions(mode, shape):
    """
    Feature: dimension coverage for isinf operator.
    Description: test isinf with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_isinf_input(shape, np.float32)
    expect = generate_expect_forward_output(torch.tensor(x))

    ms_x = ms.Tensor(x)
    if mode == "pynative":
        output = isinf_forward_func(ms_x)
    else:
        output = jit(isinf_forward_func, backend="ms_backend", jit_level="O0")(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_isinf_empty_tensor(mode):
    """
    Feature: empty tensor support for isinf operator.
    Description: test isinf with empty tensors.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_isinf_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.tensor(x))

        ms_x = ms.Tensor(x)
        if mode == "pynative":
            output = isinf_forward_func(ms_x)
        else:
            output = jit(isinf_forward_func, backend="ms_backend", jit_level="O0")(ms_x)

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["inf", "nan", "zero", "all_inf", "all_nan", "mixed"])
def test_isinf_special_values(mode, special_type):
    """
    Feature: special value handling for isinf operator.
    Description: test isinf with inf, nan, and zero values.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_special_input((2, 3, 4), np.float32, special_type)
    expect = generate_expect_forward_output(torch.tensor(x))

    ms_x = ms.Tensor(x)
    if mode == "pynative":
        output = isinf_forward_func(ms_x)
    else:
        output = jit(isinf_forward_func, backend="ms_backend", jit_level="O0")(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_isinf_non_contiguous(mode):
    """
    Feature: non-contiguous input support for isinf operator.
    Description: test isinf with non-contiguous tensor input using transpose.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_isinf_input((3, 4, 5), np.float32)

    # Create non-contiguous tensors using torch.Tensor.transpose() and mint.transpose()
    torch_x_base = torch.tensor(x)
    torch_x = torch_x_base.transpose(0, 1)
    expect = generate_expect_forward_output(torch_x)

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)

    assert not ms_x.is_contiguous()
    assert not torch_x.is_contiguous()

    if mode == "pynative":
        output = isinf_forward_func(ms_x)
    else:
        output = jit(isinf_forward_func, backend="ms_backend", jit_level="O0")(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_isinf_vmap(mode, batch_size):
    """
    Feature: vmap support for isinf operator.
    Description: test isinf with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_isinf_input((batch_size, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.tensor(x))

    vmap_isinf = vmap(isinf_forward_func, in_axes=0)
    if mode == "KBK":
        vmap_isinf = jit(vmap_isinf, backend="ms_backend", jit_level="O0")

    ms_x = ms.Tensor(x)
    output = vmap_isinf(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "dtype",
    [
        np.float16,
        np.float32,
        np.float64,
        np.complex64,
        np.complex128,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
    ],
)
def test_isinf_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for isinf operator.
    Description: test isinf with various dtypes including float, int and complex.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_isinf_input((3, 3), dtype)

    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.complex64: torch.complex64,
        np.complex128: torch.complex128,
    }

    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x)

    ms_x = ms.Tensor(x)
    if mode == "pynative":
        output = isinf_forward_func(ms_x)
    else:
        output = jit(isinf_forward_func, backend="ms_backend", jit_level="O0")(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_isinf_bfloat16(mode):
    """
    Feature: bfloat16 dtype support for isinf operator.
    Description: test isinf with bfloat16 dtype.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_isinf_input((3, 3), np.float32)

    ms_bf16 = ms.bfloat16
    torch_bf16 = torch.bfloat16

    ms_x = ms.Tensor(x, dtype=ms_bf16)
    torch_x = torch.tensor(x, dtype=torch_bf16)
    expect = generate_expect_forward_output(torch_x)

    if mode == "pynative":
        output = isinf_forward_func(ms_x)
    else:
        output = jit(isinf_forward_func, backend="ms_backend", jit_level="O0")(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_isinf_scalar(mode):
    """
    Feature: scalar input for isinf operator.
    Description: test isinf with scalar input.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test scalar with finite value
    x_finite = np.array(1.0, dtype=np.float32)
    expect_finite = generate_expect_forward_output(torch.tensor(x_finite))

    ms_x_finite = ms.Tensor(x_finite)
    if mode == "pynative":
        output_finite = isinf_forward_func(ms_x_finite)
    else:
        output_finite = jit(isinf_forward_func, backend="ms_backend", jit_level="O0")(ms_x_finite)

    allclose_nparray(expect_finite.detach().numpy(), output_finite.asnumpy())

    # Test scalar with inf value
    x_inf = np.array(np.inf, dtype=np.float32)
    expect_inf = generate_expect_forward_output(torch.tensor(x_inf))

    ms_x_inf = ms.Tensor(x_inf)
    if mode == "pynative":
        output_inf = isinf_forward_func(ms_x_inf)
    else:
        output_inf = jit(isinf_forward_func, backend="ms_backend", jit_level="O0")(ms_x_inf)

    allclose_nparray(expect_inf.detach().numpy(), output_inf.asnumpy())

    # Test scalar with nan value
    x_nan = np.array(np.nan, dtype=np.float32)
    expect_nan = generate_expect_forward_output(torch.tensor(x_nan))

    ms_x_nan = ms.Tensor(x_nan)
    if mode == "pynative":
        output_nan = isinf_forward_func(ms_x_nan)
    else:
        output_nan = jit(isinf_forward_func, backend="ms_backend", jit_level="O0")(ms_x_nan)

    allclose_nparray(expect_nan.detach().numpy(), output_nan.asnumpy())
