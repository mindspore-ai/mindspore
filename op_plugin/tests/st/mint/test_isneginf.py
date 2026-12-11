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
""" isneginf op test case """
import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import mint, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_isneginf_input(shape, dtype, seed=42):
    """Generate input data for isneginf operation"""
    np.random.seed(seed)
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-100, 100, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values for operator testing."""
    if special_type == "neg_inf":
        x = np.ones(shape, dtype=dtype)
        x[0] = -np.inf
        x[-1] = -np.inf
        return x
    if special_type == "pos_inf":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "all_neg_inf":
        return np.full(shape, -np.inf, dtype=dtype)
    if special_type == "all_pos_inf":
        return np.full(shape, np.inf, dtype=dtype)
    return generate_isneginf_input(shape, dtype)


def isneginf_forward_func(x):
    """MindSpore forward function wrapper."""
    return mint.isneginf(x)


def generate_expect_forward_output(x):
    """Generate expected output using PyTorch."""
    return torch.isneginf(x)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_isneginf_std(mode):
    """
    Feature: standard forward for isneginf operator.
    Description: test isneginf with typical parameters.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_isneginf_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.tensor(x))

    ms_x = ms.Tensor(x)
    if mode == "pynative":
        output = isneginf_forward_func(ms_x)
    else:
        output = jit(isneginf_forward_func, backend="ms_backend", jit_level="O0")(ms_x)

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
def test_isneginf_dimensions(mode, shape):
    """
    Feature: dimension coverage for isneginf operator.
    Description: test isneginf with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_isneginf_input(shape, np.float32)
    expect = generate_expect_forward_output(torch.tensor(x))

    ms_x = ms.Tensor(x)
    if mode == "pynative":
        output = isneginf_forward_func(ms_x)
    else:
        output = jit(isneginf_forward_func, backend="ms_backend", jit_level="O0")(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_isneginf_empty_tensor(mode):
    """
    Feature: empty tensor support for isneginf operator.
    Description: test isneginf with empty tensors.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_isneginf_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.tensor(x))

        ms_x = ms.Tensor(x)
        if mode == "pynative":
            output = isneginf_forward_func(ms_x)
        else:
            output = jit(isneginf_forward_func, backend="ms_backend", jit_level="O0")(ms_x)

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["neg_inf", "pos_inf", "nan", "zero", "all_neg_inf", "all_pos_inf"])
def test_isneginf_special_values(mode, special_type):
    """
    Feature: special value handling for isneginf operator.
    Description: test isneginf with neg_inf, pos_inf, nan, and zero values.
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
        output = isneginf_forward_func(ms_x)
    else:
        output = jit(isneginf_forward_func, backend="ms_backend", jit_level="O0")(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_isneginf_non_contiguous(mode):
    """
    Feature: non-contiguous input support for isneginf operator.
    Description: test isneginf with non-contiguous tensor input using transpose.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_isneginf_input((3, 4, 5), np.float32)

    # Create non-contiguous tensors using torch.Tensor.transpose() and mint.transpose()
    torch_x_base = torch.tensor(x)
    torch_x = torch_x_base.transpose(0, 1)
    expect = generate_expect_forward_output(torch_x)

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)

    assert not ms_x.is_contiguous()
    assert not torch_x.is_contiguous()

    if mode == "pynative":
        output = isneginf_forward_func(ms_x)
    else:
        output = jit(isneginf_forward_func, backend="ms_backend", jit_level="O0")(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_isneginf_vmap(mode, batch_size):
    """
    Feature: vmap support for isneginf operator.
    Description: test isneginf with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_isneginf_input((batch_size, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.tensor(x))

    vmap_isneginf = vmap(isneginf_forward_func, in_axes=0)
    if mode == "KBK":
        vmap_isneginf = jit(vmap_isneginf, backend="ms_backend", jit_level="O0")

    ms_x = ms.Tensor(x)
    output = vmap_isneginf(ms_x)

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
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
    ],
)
def test_isneginf_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for isneginf operator.
    Description: test isneginf with various dtypes including float and int.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_isneginf_input((3, 3), dtype)

    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }

    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x)

    ms_x = ms.Tensor(x)
    if mode == "pynative":
        output = isneginf_forward_func(ms_x)
    else:
        output = jit(isneginf_forward_func, backend="ms_backend", jit_level="O0")(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_isneginf_bfloat16(mode):
    """
    Feature: bfloat16 dtype support for isneginf operator.
    Description: test isneginf with bfloat16 dtype.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_isneginf_input((3, 3), np.float32)

    ms_bf16 = ms.bfloat16
    torch_bf16 = torch.bfloat16

    ms_x = ms.Tensor(x, dtype=ms_bf16)
    torch_x = torch.tensor(x, dtype=torch_bf16)
    expect = generate_expect_forward_output(torch_x)

    if mode == "pynative":
        output = isneginf_forward_func(ms_x)
    else:
        output = jit(isneginf_forward_func, backend="ms_backend", jit_level="O0")(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_isneginf_mixed_special_values(mode):
    """
    Feature: mixed special values for isneginf operator.
    Description: test isneginf with mixed inf, -inf, and nan values.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = np.array(
        [
            1.0,
            -np.inf,
            np.inf,
            np.nan,
            0.0,
            -np.inf,
            -1.0,
            np.nan,
            2.0,
            -2.0,
            -np.inf,
            np.inf,
        ],
        dtype=np.float32,
    ).reshape(3, 4)

    expect = generate_expect_forward_output(torch.tensor(x))

    ms_x = ms.Tensor(x)
    if mode == "pynative":
        output = isneginf_forward_func(ms_x)
    else:
        output = jit(isneginf_forward_func, backend="ms_backend", jit_level="O0")(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_isneginf_scalar(mode):
    """
    Feature: scalar input for isneginf operator.
    Description: test isneginf with scalar input.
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
        output_finite = isneginf_forward_func(ms_x_finite)
    else:
        output_finite = jit(isneginf_forward_func, backend="ms_backend", jit_level="O0")(ms_x_finite)

    allclose_nparray(expect_finite.detach().numpy(), output_finite.asnumpy())

    # Test scalar with neg_inf value
    x_neg_inf = np.array(-np.inf, dtype=np.float32)
    expect_neg_inf = generate_expect_forward_output(torch.tensor(x_neg_inf))

    ms_x_neg_inf = ms.Tensor(x_neg_inf)
    if mode == "pynative":
        output_neg_inf = isneginf_forward_func(ms_x_neg_inf)
    else:
        output_neg_inf = jit(isneginf_forward_func, backend="ms_backend", jit_level="O0")(ms_x_neg_inf)

    allclose_nparray(expect_neg_inf.detach().numpy(), output_neg_inf.asnumpy())

    # Test scalar with pos_inf value
    x_pos_inf = np.array(np.inf, dtype=np.float32)
    expect_pos_inf = generate_expect_forward_output(torch.tensor(x_pos_inf))

    ms_x_pos_inf = ms.Tensor(x_pos_inf)
    if mode == "pynative":
        output_pos_inf = isneginf_forward_func(ms_x_pos_inf)
    else:
        output_pos_inf = jit(isneginf_forward_func, backend="ms_backend", jit_level="O0")(ms_x_pos_inf)

    allclose_nparray(expect_pos_inf.detach().numpy(), output_pos_inf.asnumpy())

    # Test scalar with nan value
    x_nan = np.array(np.nan, dtype=np.float32)
    expect_nan = generate_expect_forward_output(torch.tensor(x_nan))

    ms_x_nan = ms.Tensor(x_nan)
    if mode == "pynative":
        output_nan = isneginf_forward_func(ms_x_nan)
    else:
        output_nan = jit(isneginf_forward_func, backend="ms_backend", jit_level="O0")(ms_x_nan)

    allclose_nparray(expect_nan.detach().numpy(), output_nan.asnumpy())
