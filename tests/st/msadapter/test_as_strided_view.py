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
"""Ascend storage alias and gradient regression for Adapter as_strided."""
import os
import numpy as np
import pytest
import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("method", [False, True])
def test_as_strided_alias_and_gradient(method):
    """
    Feature: Shared storage views used by FSDP.
    Description: Write both directions, inherit offsets and differentiate a strided view.
    Expectation: Existing views see refreshed weights and gradients reach their source.
    """
    ms.set_device("Ascend", device_id=int(os.environ.get("DEVICE_ID", "0")))
    source = msa.tensor(np.arange(12, dtype=np.float32)).to("npu")
    view = source.as_strided((2, 3), (1, 2), 1) if method else msa.as_strided(source, (2, 3), (1, 2), 1)
    np.testing.assert_array_equal(view.asnumpy(), [[1, 3, 5], [2, 4, 6]])
    view.add_(10)
    np.testing.assert_array_equal(source.asnumpy()[1:7], np.arange(1, 7) + 10)
    source.add_(2)
    np.testing.assert_array_equal(view.asnumpy(), [[13, 15, 17], [14, 16, 18]])
    inherited = msa.as_strided(view, (2,), (1,))
    np.testing.assert_array_equal(inherited.asnumpy(), [13, 14])
    absolute = msa.as_strided(view, (2,), (1,), 0)
    np.testing.assert_array_equal(absolute.asnumpy(), [2, 13])
    source.requires_grad_(True)
    msa.as_strided(source, (2, 3), (1, 2), 1).sum().backward()
    expected = np.zeros(12, np.float32)
    expected[1:7] = 1
    np.testing.assert_array_equal(source.grad.asnumpy(), expected)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard")
def test_as_strided_invalid_bounds():
    """
    Feature: View bounds checks.
    Description: Request data outside the source storage.
    Expectation: The native implementation rejects the request before accessing data.
    """
    ms.set_device("Ascend", device_id=int(os.environ.get("DEVICE_ID", "0")))
    source = msa.tensor(np.arange(4, dtype=np.float32)).to("npu")
    with pytest.raises((RuntimeError, ValueError)):
        msa.as_strided(source, (4,), (1,), 1)
