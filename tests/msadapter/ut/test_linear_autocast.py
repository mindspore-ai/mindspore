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
"""Regression coverage for linear under autocast."""

import mindspore as ms
from mindspore import msadapter as msa
import mindspore.msadapter.nn.functional as F
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_linear_casts_operands_under_autocast():
    """
    Feature: torch.autocast around F.linear.
    Description: Call linear with fp32 input and bf16 weight inside CPU autocast.
    Expectation: Operands are promoted to the autocast dtype and the result is bf16.
    """
    ms.set_device("CPU")
    inputs = msa.randn(2, 4, dtype=msa.float32)
    weight = msa.randn(3, 4, dtype=msa.bfloat16)
    with msa.autocast(device_type="cpu", dtype=msa.bfloat16):
        output = F.linear(inputs, weight)
    assert output.dtype == msa.bfloat16
    assert tuple(output.shape) == (2, 3)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_linear_without_autocast_rejects_mismatched_dtype():
    """
    Feature: F.linear dtype validation without autocast.
    Description: Call linear with fp32 input and bf16 weight outside autocast.
    Expectation: The dtype mismatch is still reported by the underlying operator.
    """
    ms.set_device("CPU")
    inputs = msa.randn(2, 4, dtype=msa.float32)
    weight = msa.randn(3, 4, dtype=msa.bfloat16)
    try:
        output = F.linear(inputs, weight)
        # Pynative reports type errors lazily, so force evaluation of the output metadata.
        _ = output.shape
    except Exception as exc:  # pylint: disable=broad-except
        assert "dtype" in str(exc) or "Dense" in str(exc)
    else:
        raise AssertionError("linear should reject mismatched dtypes without autocast")


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_linear_autocast_preserves_double():
    """
    Feature: Double precision linear under autocast.
    Description: Pass double input, weight and bias that would round in bfloat16.
    Expectation: Both the output dtype and the double precision result are preserved.
    """
    ms.set_device("CPU")
    inputs = msa.tensor([[1.001]], dtype=msa.float64)
    weight = msa.tensor([[1.002]], dtype=msa.float64)
    bias = msa.tensor([0.003], dtype=msa.float64)
    with msa.autocast(device_type="cpu", dtype=msa.bfloat16):
        output = F.linear(inputs, weight, bias)
    assert output.dtype == msa.float64
    assert abs(output.item() - (1.001 * 1.002 + 0.003)) < 1e-12
