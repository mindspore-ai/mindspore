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
"""Tests for the aten.sigmoid_backward registration in the msadapter aten namespace."""

import numpy as np
import pytest

from tests.mark_utils import arg_mark

# Importing the frontend registers the ``msadapter`` alias used by the torch proxy.
from mindspore import msadapter as msa  # noqa: F401  # pylint: disable=unused-import
import torch


# Inputs chosen to be non-power-of-two so that the two multiplication orders
# ``(grad_output * output) * (1 - output)`` and
# ``(grad_output * (1 - output)) * output`` round differently in float32.
_F32_OUTPUT = [0.3, 0.7, 0.9, 0.1234567]
_F32_GRAD_OUTPUT = [0.1, 0.3, 0.1, 0.1234567]


def _sigmoid_backward_ref(grad_output, output):
    """Independent float64 reference: grad_output * output * (1 - output)."""
    grad = np.asarray(grad_output, dtype=np.float64)
    out = np.asarray(output, dtype=np.float64)
    return grad * out * (1.0 - out)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_aten_sigmoid_backward_float32():
    """
    Feature: aten.sigmoid_backward.
    Description: The float32 result must match the independent float64 reference
                 within a tiny tolerance, on inputs that distinguish the two
                 multiplication orders.
    Expectation: The result is within 1e-6 of the float64 reference.
    """
    output = msa.tensor(_F32_OUTPUT, dtype=msa.float32)
    grad_output = msa.tensor(_F32_GRAD_OUTPUT, dtype=msa.float32)

    actual = torch.ops.aten.sigmoid_backward.default(grad_output, output)
    expected = _sigmoid_backward_ref(grad_output.asnumpy(), output.asnumpy()).astype(np.float32)

    np.testing.assert_allclose(actual.asnumpy(), expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize('dtype', [msa.float16, msa.bfloat16])
@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_aten_sigmoid_backward_low_precision(dtype):
    """
    Feature: aten.sigmoid_backward.
    Description: The operator works for float16 and bfloat16 inputs.
    Expectation: The result is close to the float64 reference within the
                 precision of the dtype.
    """
    output = msa.tensor(_F32_OUTPUT, dtype=dtype)
    grad_output = msa.tensor(_F32_GRAD_OUTPUT, dtype=dtype)

    actual = torch.ops.aten.sigmoid_backward.default(grad_output, output)
    expected = _sigmoid_backward_ref(grad_output.asnumpy(), output.asnumpy())

    np.testing.assert_allclose(
        np.asarray(actual.asnumpy(), dtype=np.float32), expected, rtol=1e-2, atol=1e-3
    )


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_aten_unsupported_op_still_raises():
    """
    Feature: aten namespace fallback.
    Description: Unregistered aten ops must keep raising NotImplementedError.
    Expectation: NotImplementedError is raised with a clear message.
    """
    with pytest.raises(NotImplementedError):
        torch.ops.aten.not_implemented_op.default(msa.tensor([1.0]))
