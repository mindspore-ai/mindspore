# Copyright 2025 Huawei Technologies Co., Ltd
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
""" histc op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import context, jit, mint, vmap
import torch
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def _set_mode(mode):
    ms.set_device("CPU")
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_random_input(shape, dtype):
    """Generate random input data based on dtype."""
    return np.random.uniform(-10, 10, size=shape).astype(dtype)


def generate_expect_forward_output(x, bins=100, min_val=0, max_val=0):
    """Generate expected forward output using PyTorch."""
    return torch.histc(x, bins=bins, min=min_val, max=max_val)


def histc_forward_func(x, bins=100, min_val=0, max_val=0):
    """MindSpore forward wrapper."""
    return mint.histc(x, bins=bins, min=min_val, max=max_val)


KBK_FORWARD = jit(histc_forward_func, backend="ms_backend", jit_level="O0")


def histc_forward(mode, x, bins=100, min_val=0, max_val=0):
    """Run forward under pynative/KBK mode."""
    if mode == "pynative":
        return histc_forward_func(x, bins=bins, min_val=min_val, max_val=max_val)
    return KBK_FORWARD(x, bins=bins, min_val=min_val, max_val=max_val)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_histc_std(mode):
    """
    Feature: standard forward.
    Description: compare mint.histc with torch.histc on typical float input.
    Expectation: forward results match torch.
    """
    _set_mode(mode)
    x_np = generate_random_input((100,), np.float32)
    bins = 10
    min_val = -10.0
    max_val = 10.0

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, bins=bins, min_val=min_val, max_val=max_val)

    ms_x = ms.Tensor(x_np)
    out = histc_forward(mode, ms_x, bins=bins, min_val=min_val, max_val=max_val)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("bins", [5, 10, 50, 100, 256])
def test_histc_custom_bins(mode, bins):
    """
    Feature: custom bins count.
    Description: test histc with various bin counts.
    Expectation: forward results match torch.
    """
    _set_mode(mode)
    x_np = generate_random_input((200,), np.float32)
    min_val = -10.0
    max_val = 10.0

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, bins=bins, min_val=min_val, max_val=max_val)

    ms_x = ms.Tensor(x_np)
    out = histc_forward(mode, ms_x, bins=bins, min_val=min_val, max_val=max_val)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "min_max_pair",
    [
        (-5.0, 5.0),
        (0.0, 10.0),
        (-10.0, 0.0),
        (-100.0, 100.0),
        (0.5, 9.5),
    ],
)
def test_histc_custom_range(mode, min_max_pair):
    """
    Feature: custom range.
    Description: test histc with various min/max ranges.
    Expectation: forward results match torch.
    """
    _set_mode(mode)
    min_val, max_val = min_max_pair
    x_np = np.random.uniform(min_val - 1, max_val + 1, size=(150,)).astype(np.float32)
    bins = 20

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, bins=bins, min_val=min_val, max_val=max_val)

    ms_x = ms.Tensor(x_np)
    out = histc_forward(mode, ms_x, bins=bins, min_val=min_val, max_val=max_val)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_histc_auto_range(mode):
    """
    Feature: auto range detection.
    Description: test histc with min=max=0 for automatic range detection.
    Expectation: forward results match torch.
    """
    _set_mode(mode)
    x_np = generate_random_input((100,), np.float32)
    bins = 10

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, bins=bins, min_val=0, max_val=0)

    ms_x = ms.Tensor(x_np)
    out = histc_forward(mode, ms_x, bins=bins, min_val=0, max_val=0)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_histc_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage.
    Description: compare mint.histc with torch.histc across float dtypes.
    Expectation: forward results match torch.
    """
    _set_mode(mode)
    x_np = generate_random_input((100,), dtype)
    torch_dtype = torch.float32 if dtype == np.float32 else torch.float64
    bins = 15
    min_val = -10.0
    max_val = 10.0

    torch_x = torch.tensor(x_np, dtype=torch_dtype)
    expect = generate_expect_forward_output(torch_x, bins=bins, min_val=min_val, max_val=max_val)

    ms_x = ms.Tensor(x_np)
    out = histc_forward(mode, ms_x, bins=bins, min_val=min_val, max_val=max_val)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape",
    [
        (50,),
        (10, 10),
        (5, 5, 5),
        (2, 3, 4, 5),
        (2, 2, 2, 2, 2),
    ],
)
def test_histc_multidim(mode, shape):
    """
    Feature: multi-dimensional input.
    Description: test histc with various input shapes (flattened for histogram).
    Expectation: forward results match torch.
    """
    _set_mode(mode)
    x_np = generate_random_input(shape, np.float32)
    bins = 10
    min_val = -10.0
    max_val = 10.0

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, bins=bins, min_val=min_val, max_val=max_val)

    ms_x = ms.Tensor(x_np)
    out = histc_forward(mode, ms_x, bins=bins, min_val=min_val, max_val=max_val)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_histc_special_values(mode):
    """
    Feature: special value handling.
    Description: test histc with NaN and Inf values (should be ignored).
    Expectation: forward results match torch.
    """
    _set_mode(mode)
    x_np = np.array([1.0, 2.0, 3.0, float("nan"), 4.0, float("inf"), 5.0, -float("inf")], dtype=np.float32)
    bins = 5
    min_val = 0.0
    max_val = 6.0

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, bins=bins, min_val=min_val, max_val=max_val)

    ms_x = ms.Tensor(x_np)
    out = histc_forward(mode, ms_x, bins=bins, min_val=min_val, max_val=max_val)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_histc_out_of_range(mode):
    """
    Feature: out of range handling.
    Description: test histc when some values are outside [min, max] range.
    Expectation: forward results match torch (out-of-range values ignored).
    """
    _set_mode(mode)
    x_np = np.array([-20.0, -5.0, 0.0, 5.0, 10.0, 20.0, 100.0], dtype=np.float32)
    bins = 10
    min_val = -10.0
    max_val = 10.0

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, bins=bins, min_val=min_val, max_val=max_val)

    ms_x = ms.Tensor(x_np)
    out = histc_forward(mode, ms_x, bins=bins, min_val=min_val, max_val=max_val)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_histc_uniform_distribution(mode):
    """
    Feature: uniform distribution.
    Description: test histc with uniformly distributed values.
    Expectation: histogram bins should be roughly equal.
    """
    _set_mode(mode)
    x_np = np.linspace(-10, 10, 1000).astype(np.float32)
    bins = 10
    min_val = -10.0
    max_val = 10.0

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, bins=bins, min_val=min_val, max_val=max_val)

    ms_x = ms.Tensor(x_np)
    out = histc_forward(mode, ms_x, bins=bins, min_val=min_val, max_val=max_val)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_histc_dynamic_shape(mode):
    """
    Feature: dynamic shape support.
    Description: test histc with dynamic input shapes.
    Expectation: forward results match torch.
    """
    _set_mode(mode)

    for size in [50, 100, 200, 500]:
        x_np = generate_random_input((size,), np.float32)
        bins = 20
        min_val = -10.0
        max_val = 10.0

        torch_x = torch.tensor(x_np, dtype=torch.float32)
        expect = generate_expect_forward_output(torch_x, bins=bins, min_val=min_val, max_val=max_val)

        ms_x = ms.Tensor(x_np)
        out = histc_forward(mode, ms_x, bins=bins, min_val=min_val, max_val=max_val)

        allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
@pytest.mark.parametrize("batch_size", [8, 16, 32])
def test_histc_vmap(mode, batch_size):
    """
    Feature: vmap support.
    Description: test histc with vmap batching.
    Expectation: forward results match torch for each batch element.
    """
    _set_mode(mode)
    x_np = generate_random_input((batch_size, 50), np.float32)
    bins = 10
    min_val = -10.0
    max_val = 10.0

    def single_histc(x):
        return mint.histc(x, bins=bins, min=min_val, max=max_val)

    vmapped_histc = vmap(single_histc)
    ms_x = ms.Tensor(x_np)
    out = vmapped_histc(ms_x)

    for i in range(batch_size):
        torch_x = torch.tensor(x_np[i], dtype=torch.float32)
        expect = generate_expect_forward_output(torch_x, bins=bins, min_val=min_val, max_val=max_val)
        allclose_nparray(expect.detach().numpy(), out[i].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_histc_default_params(mode):
    """
    Feature: default parameters.
    Description: test histc with default bins, min, max values.
    Expectation: forward results match torch.
    """
    _set_mode(mode)
    x_np = generate_random_input((500,), np.float32)

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = torch.histc(torch_x)

    ms_x = ms.Tensor(x_np)
    out = mint.histc(ms_x)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_histc_single_value(mode):
    """
    Feature: single value input.
    Description: test histc with single element input.
    Expectation: forward results match torch.
    """
    _set_mode(mode)
    x_np = np.array([5.0], dtype=np.float32)
    bins = 10
    min_val = 0.0
    max_val = 10.0

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, bins=bins, min_val=min_val, max_val=max_val)

    ms_x = ms.Tensor(x_np)
    out = histc_forward(mode, ms_x, bins=bins, min_val=min_val, max_val=max_val)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_histc_large_input(mode):
    """
    Feature: large input.
    Description: test histc with large input tensor.
    Expectation: forward results match torch.
    """
    _set_mode(mode)
    x_np = generate_random_input((10000,), np.float32)
    bins = 100
    min_val = -10.0
    max_val = 10.0

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, bins=bins, min_val=min_val, max_val=max_val)

    ms_x = ms.Tensor(x_np)
    out = histc_forward(mode, ms_x, bins=bins, min_val=min_val, max_val=max_val)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_histc_empty_tensor(mode):
    """
    Feature: empty tensor input.
    Description: test histc with empty input tensor.
    Expectation: forward results match torch.
    """
    _set_mode(mode)
    x_np = np.array([], dtype=np.float32)
    bins = 10
    min_val = -1.0
    max_val = 1.0

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, bins=bins, min_val=min_val, max_val=max_val)

    ms_x = ms.Tensor(x_np)
    out = histc_forward(mode, ms_x, bins=bins, min_val=min_val, max_val=max_val)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_histc_non_contiguous_input(mode):
    """
    Feature: non-contiguous input.
    Description: test histc with non-contiguous input tensor.
    Expectation: forward results match torch.
    """
    _set_mode(mode)
    x_np = generate_random_input((4, 6), np.float32)
    bins = 12
    min_val = -10.0
    max_val = 10.0

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    torch_nc = torch_x.t()
    expect = generate_expect_forward_output(torch_nc, bins=bins, min_val=min_val, max_val=max_val)

    ms_x = ms.Tensor(x_np)
    ms_nc = ms_x.transpose()
    out = histc_forward(mode, ms_nc, bins=bins, min_val=min_val, max_val=max_val)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
