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
"""mint.unique functional tests."""
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import mint, jit

from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def unique_forward_func(input_x, is_sorted=True, return_inverse=False, return_counts=False, dim=None):
    """MindSpore forward wrapper for mint.unique."""
    return mint.unique(
        input_x, sorted=is_sorted, return_inverse=return_inverse, return_counts=return_counts, dim=dim
    )


def unique_forward(mode, input_x, is_sorted=True, return_inverse=False, return_counts=False, dim=None):
    """Execute mint.unique in pynative or KBK mode."""
    if mode == "pynative":
        return unique_forward_func(input_x, is_sorted, return_inverse, return_counts, dim)
    return jit(unique_forward_func, backend="ms_backend", jit_level="O0")(
        input_x, is_sorted, return_inverse, return_counts, dim
    )


def torch_unique(input_x, is_sorted=True, return_inverse=False, return_counts=False, dim=None):
    """PyTorch reference for unique."""
    return torch.unique(
        input_x, sorted=is_sorted, return_inverse=return_inverse, return_counts=return_counts, dim=dim
    )


def to_numpy(value):
    """Convert MindSpore tensor or scalar-like value to numpy array."""
    if isinstance(value, ms.Tensor):
        return value.asnumpy()
    return np.array(value)


def compare_unique_outputs(ms_output, torch_output, return_inverse, return_counts):
    """Compare unique outputs under different return flags."""
    if return_inverse and return_counts:
        ms_y, ms_inverse, ms_counts = ms_output
        pt_y, pt_inverse, pt_counts = torch_output
        allclose_nparray(pt_y.detach().numpy(), to_numpy(ms_y), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(pt_inverse.detach().numpy(), to_numpy(ms_inverse), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(pt_counts.detach().numpy(), to_numpy(ms_counts), rtol=0, atol=0, equal_nan=True)
        return
    if return_inverse:
        ms_y, ms_inverse = ms_output
        pt_y, pt_inverse = torch_output
        allclose_nparray(pt_y.detach().numpy(), to_numpy(ms_y), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(pt_inverse.detach().numpy(), to_numpy(ms_inverse), rtol=0, atol=0, equal_nan=True)
        return
    if return_counts:
        ms_y, ms_counts = ms_output
        pt_y, pt_counts = torch_output
        allclose_nparray(pt_y.detach().numpy(), to_numpy(ms_y), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(pt_counts.detach().numpy(), to_numpy(ms_counts), rtol=0, atol=0, equal_nan=True)
        return

    allclose_nparray(torch_output.detach().numpy(), to_numpy(ms_output), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("is_sorted", [True, False])
@pytest.mark.parametrize("return_inverse, return_counts", [(False, False), (True, False), (False, True), (True, True)])
def test_unique_basic(mode, is_sorted, return_inverse, return_counts):
    """
    Feature: mint.unique basic cases.
    Description: verify forward outputs for different return flags and sort options.
    Expectation: outputs match torch.unique.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = np.array([3, 1, 2, 3, 2, 1, 4], dtype=np.int32)
    ms_x = ms.Tensor(x)
    pt_x = torch.tensor(x)

    ms_output = unique_forward(
        mode, ms_x, is_sorted=is_sorted, return_inverse=return_inverse, return_counts=return_counts, dim=None
    )
    pt_output = torch_unique(
        pt_x, is_sorted=is_sorted, return_inverse=return_inverse, return_counts=return_counts, dim=None
    )
    compare_unique_outputs(ms_output, pt_output, return_inverse, return_counts)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.bool_, np.int32, np.int64, np.float32, np.float64])
def test_unique_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage.
    Description: verify unique for common dtypes supported on CPU.
    Expectation: outputs match torch.unique.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = np.array([1, 1, 2, 3, 3, 4], dtype=dtype)
    ms_output = unique_forward(mode, ms.Tensor(x), is_sorted=True, return_inverse=True, return_counts=True, dim=None)
    pt_output = torch_unique(torch.tensor(x), is_sorted=True, return_inverse=True, return_counts=True, dim=None)
    compare_unique_outputs(ms_output, pt_output, True, True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("return_inverse, return_counts", [(False, False), (True, False), (False, True), (True, True)])
def test_unique_dim(mode, return_inverse, return_counts):
    """
    Feature: mint.unique with dim argument.
    Description: verify output/inverse/counts selection when running unique along a dimension.
    Expectation: outputs match torch.unique.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = np.array([[1, 2], [1, 2], [3, 4], [1, 2], [5, 6]], dtype=np.int64)
    ms_x = ms.Tensor(x)
    pt_x = torch.tensor(x)

    ms_output = unique_forward(
        mode, ms_x, is_sorted=True, return_inverse=return_inverse, return_counts=return_counts, dim=0
    )
    pt_output = torch_unique(pt_x, is_sorted=True, return_inverse=return_inverse, return_counts=return_counts, dim=0)
    compare_unique_outputs(ms_output, pt_output, return_inverse, return_counts)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(), (2,), (2, 3), (2, 2, 3), (1, 2, 2, 3), (1, 1, 2, 2, 3), (1, 1, 1, 2, 2, 3),
                                   (1, 1, 1, 1, 2, 2, 3), (1, 1, 1, 1, 1, 2, 2, 3)])
def test_unique_dimension_coverage(mode, shape):
    """
    Feature: dimension coverage.
    Description: verify unique behavior from 0D to 8D inputs.
    Expectation: outputs match torch.unique.
    """
    if mode == "KBK" and shape == ():
        pytest.xfail(
            "KBK mode infers int32 for 0D inverse/counts dtype, "
            "but libtorch 2.7.1 at::unique_dim_out always returns int64."
        )
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = np.random.randint(0, 4, size=shape).astype(np.int64) if shape != () else np.array(2, dtype=np.int64)
    ms_output = unique_forward(mode, ms.Tensor(x), is_sorted=True, return_inverse=True, return_counts=True, dim=None)
    pt_output = torch_unique(torch.tensor(x), is_sorted=True, return_inverse=True, return_counts=True, dim=None)
    compare_unique_outputs(ms_output, pt_output, True, True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_case", ["inf", "nan"])
def test_unique_inf_nan(mode, special_case):
    """
    Feature: inf and nan handling.
    Description: verify unique behavior on tensors containing inf or nan.
    Expectation: outputs match torch.unique.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    if special_case == "inf":
        x = np.array([np.inf, np.inf, -np.inf, 1.0, 1.0], dtype=np.float32)
    else:
        x = np.array([np.nan, np.nan, 1.0, np.nan, np.nan], dtype=np.float32)
    ms_output = unique_forward(mode, ms.Tensor(x), is_sorted=True, return_inverse=True, return_counts=True, dim=None)
    pt_output = torch_unique(torch.tensor(x), is_sorted=True, return_inverse=True, return_counts=True, dim=None)
    compare_unique_outputs(ms_output, pt_output, True, True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_unique_empty_tensor(mode):
    """
    Feature: empty tensor support.
    Description: verify unique behavior on empty tensors.
    Expectation: outputs match torch.unique.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    for shape in [(0,), (2, 0)]:
        x = np.empty(shape, dtype=np.float32)
        ms_x = ms.Tensor(x)
        pt_x = torch.tensor(x)
        ms_output = unique_forward(mode, ms_x, is_sorted=True, return_inverse=True, return_counts=True, dim=None)
        pt_output = torch_unique(pt_x, is_sorted=True, return_inverse=True, return_counts=True, dim=None)
        compare_unique_outputs(ms_output, pt_output, True, True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_unique_dynamic_shape_style(mode):
    """
    Feature: dynamic shape style coverage.
    Description: run unique with varying concrete shapes in same test flow.
    Expectation: outputs match torch.unique.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    for shape in [(2, 3), (4, 2), (1, 5)]:
        x = np.random.randint(0, 6, size=shape).astype(np.int32)
        ms_output = unique_forward(
            mode, ms.Tensor(x), is_sorted=True, return_inverse=True, return_counts=True, dim=None
        )
        pt_output = torch_unique(
            torch.tensor(x), is_sorted=True, return_inverse=True, return_counts=True, dim=None
        )
        compare_unique_outputs(ms_output, pt_output, True, True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_unique_non_contiguous(mode):
    """
    Feature: non-contiguous input support.
    Description: verify unique for non-contiguous tensor input.
    Expectation: outputs match torch.unique.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = np.array([[1, 2, 1], [3, 3, 4]], dtype=np.int32)
    pt_base = torch.tensor(x)
    pt_x = pt_base.transpose(0, 1)
    ms_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_base, 0, 1)

    assert not pt_x.is_contiguous()
    assert not ms_x.is_contiguous()

    ms_output = unique_forward(mode, ms_x, is_sorted=False, return_inverse=True, return_counts=True, dim=None)
    pt_output = torch_unique(pt_x, is_sorted=False, return_inverse=True, return_counts=True, dim=None)
    compare_unique_outputs(ms_output, pt_output, True, True)
