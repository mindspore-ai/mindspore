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
"""Contract tests for PyTorch-compatible ``torch.conv1d``."""

# Import order intentionally installs the MSAdapter Torch proxy first.
# pylint: disable=wrong-import-order

import pytest

from mindspore import msadapter as msa
from torch import conv1d as torch_conv1d
from torch.nn.functional import conv1d as torch_functional_conv1d


def test_conv1d_exports_and_basic_output_shapes():
    """
    Feature: Public conv1d exports and output shapes.
    Description: Call torch.conv1d through batched and unbatched input forms.
    Expectation: Exports share the same implementation and shapes match PyTorch conv1d.
    """
    assert torch_conv1d is msa.conv1d
    assert torch_functional_conv1d is msa.nn.functional.conv1d
    weight = msa.tensor([[[1.0, 1.0]]])
    batched = msa.tensor([[[1.0, 2.0, 3.0]]])
    unbatched = msa.tensor([[1.0, 2.0, 3.0]])
    batched_out = torch_conv1d(batched, weight)
    unbatched_out = torch_conv1d(unbatched, weight)
    assert batched_out.shape == (1, 1, 2)
    assert unbatched_out.shape == (1, 2)
    assert batched_out.tolist() == [[[3.0, 5.0]]]
    assert unbatched_out.tolist() == [[3.0, 5.0]]
    assert torch_functional_conv1d(unbatched, weight).tolist() == [[3.0, 5.0]]


def test_conv1d_stride_padding_dilation_and_bias():
    """
    Feature: Conv1d numeric semantics.
    Description: Check stride, zero padding, dilation, bias addition and same/valid padding.
    Expectation: Values and output shapes match convolution formulas.
    """
    x = msa.tensor([[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]])
    weight = msa.tensor([[[1.0, 1.0]]])
    assert torch_conv1d(x, weight).tolist() == [[[3.0, 5.0, 7.0, 9.0, 11.0]]]
    assert torch_conv1d(x, weight, stride=2).tolist() == [[[3.0, 7.0, 11.0]]]
    assert torch_conv1d(x, weight, padding=1).tolist() == [[[1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 6.0]]]
    assert torch_conv1d(x, weight, dilation=2).tolist() == [[[4.0, 6.0, 8.0, 10.0]]]
    bias = msa.tensor([5.0])
    assert torch_conv1d(x, weight, bias=bias).tolist() == [[[8.0, 10.0, 12.0, 14.0, 16.0]]]
    assert torch_conv1d(x, weight, padding=(1,)).tolist() == [[[1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 6.0]]]
    same = torch_conv1d(x, weight, padding="same")
    valid = torch_conv1d(x, weight, padding="valid")
    assert same.shape == (1, 1, 6)
    assert valid.tolist() == [[[3.0, 5.0, 7.0, 9.0, 11.0]]]
    even_same = torch_conv1d(x, msa.tensor([[[1.0, 1.0, 1.0]]]), padding="same")
    assert even_same.shape == (1, 1, 6)


def test_conv1d_groups_dtypes_and_complex():
    """
    Feature: Grouped convolution, dtype preservation and complex decomposition.
    Description: Exercise groups=2, float dtypes, and complex64 convolution.
    Expectation: Grouped channels and dtypes are preserved, and complex output matches real/imag math.
    """
    x = msa.tensor([[[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]])
    weight = msa.tensor([[[2.0]], [[3.0]]])
    out = torch_conv1d(x, weight, groups=2)
    assert out.shape == (1, 2, 3)
    assert out.tolist() == [[[2.0, 4.0, 6.0], [30.0, 60.0, 90.0]]]

    for dtype in (msa.float32, msa.float16, msa.bfloat16, msa.float64):
        source = msa.tensor([[[1.0, 2.0, 3.0]]], dtype=dtype)
        kernel = msa.tensor([[[1.0, 1.0]]], dtype=dtype)
        result = torch_conv1d(source, kernel)
        assert result.dtype == dtype
        assert result.shape == (1, 1, 2)

    complex_out = torch_conv1d(
        msa.tensor([[[1.0 + 2.0j, 3.0 + 1.0j]]], dtype=msa.complex64),
        msa.tensor([[[1.0 + 1.0j, 2.0 + 0.0j]]], dtype=msa.complex64))
    assert complex_out.dtype == msa.complex64
    assert complex_out.real.tolist() == [[[5.0]]]
    assert complex_out.imag.tolist() == [[[5.0]]]
    complex_bias_out = torch_conv1d(
        msa.tensor([[[1.0 + 2.0j, 3.0 + 1.0j]]], dtype=msa.complex64),
        msa.tensor([[[1.0 + 1.0j, 2.0 + 0.0j]]], dtype=msa.complex64),
        bias=msa.tensor([0.5 - 1.5j], dtype=msa.complex64))
    assert complex_bias_out.real.tolist() == [[[5.5]]]
    assert complex_bias_out.imag.tolist() == [[[3.5]]]


def test_conv1d_argument_validation():
    """
    Feature: Conv1d validation errors.
    Description: Pass malformed shapes, dtypes, bias, stride, padding and grouping arguments.
    Expectation: PyTorch-compatible exception classes and messages are raised before kernel execution.
    """
    x = msa.tensor([[[1.0, 2.0, 3.0]]])
    weight = msa.tensor([[[1.0, 1.0]]])
    with pytest.raises(RuntimeError, match="Expected 2D \\(unbatched\\) or 3D \\(batched\\) input"):
        torch_conv1d(msa.tensor([1.0, 2.0]), weight)
    with pytest.raises(RuntimeError, match="weight should have at least three dimensions"):
        torch_conv1d(x, msa.tensor([1.0, 1.0]))
    with pytest.raises(RuntimeError, match="Expected 4-dimensional input for 4-dimensional weight"):
        torch_conv1d(x, msa.tensor([[[[1.0, 1.0]]]]))
    with pytest.raises(RuntimeError, match="expected scalar type Float but found c10::Half"):
        torch_conv1d(x, msa.tensor([[[1.0, 1.0]]], dtype=msa.float16))
    with pytest.raises(RuntimeError, match="bias type"):
        torch_conv1d(x, weight, bias=msa.tensor([1.0], dtype=msa.float16))
    with pytest.raises(RuntimeError, match="expected bias to be 1-dimensional"):
        torch_conv1d(x, weight, bias=msa.tensor([1.0, 2.0]))
    with pytest.raises(RuntimeError, match="non-positive groups"):
        torch_conv1d(x, weight, groups=0)
    with pytest.raises(RuntimeError, match="expected weight to be at least 2"):
        torch_conv1d(x, msa.tensor([[[1.0, 1.0]]]), bias=msa.tensor([1.0]), groups=2)
    with pytest.raises(RuntimeError, match="expected weight to be divisible"):
        torch_conv1d(x, msa.tensor([[[1.0]], [[1.0]], [[1.0]]]), groups=2)
    with pytest.raises(RuntimeError, match="expected input"):
        torch_conv1d(msa.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]]), weight)
    with pytest.raises(RuntimeError, match="negative padding"):
        torch_conv1d(x, weight, padding=-1)
    with pytest.raises(RuntimeError, match="non-positive stride"):
        torch_conv1d(x, weight, stride=0)
    with pytest.raises(RuntimeError, match="dilation should be greater than zero"):
        torch_conv1d(x, weight, dilation=0)
    with pytest.raises(RuntimeError, match="Invalid padding string"):
        torch_conv1d(x, weight, padding="reflect")
    with pytest.raises(RuntimeError, match="padding='same' is not supported for strided"):
        torch_conv1d(x, weight, stride=2, padding="same")
    with pytest.raises(RuntimeError, match="single integer value or a list of 1 values"):
        torch_conv1d(x, weight, stride=(1, 1))
    with pytest.raises(RuntimeError, match="single integer value or a list of 1 values"):
        torch_conv1d(x, weight, padding=(0, 0))
    with pytest.raises(TypeError):
        torch_conv1d(x, weight, stride="1")
    with pytest.raises(TypeError):
        torch_conv1d([[[1.0]]], weight)
    with pytest.raises(TypeError):
        torch_conv1d(x, weight, bias=[1.0])
    with pytest.raises(RuntimeError, match="Kernel size can't be greater than actual input size"):
        torch_conv1d(x, msa.tensor([[[1.0, 1.0, 1.0, 1.0, 1.0]]]))
    with pytest.raises(RuntimeError, match="bias type"):
        torch_conv1d(msa.tensor([1.0, 2.0]), weight, bias=msa.tensor([1.0], dtype=msa.float16))
