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
"""Ascend checks for the two scaled additions in Muon."""
import os

import numpy as np
import pytest

from tests.mark_utils import arg_mark
import mindspore as ms
from mindspore import msadapter as msa
import torch  # pylint: disable=wrong-import-order  # The adapter installs the torch proxy.


@pytest.mark.skipif(not all(hasattr(ms.mint, name) for name in ("_foreach_add", "_foreach_add_")),
                    reason="Requires native mint foreach additions")
@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_foreach_add_rounding():
    """
    Feature: Scaled foreach additions through the torch proxy.
    Description: Update momentum in FP32 and then apply a BF16 update to FP32 parameters.
    Expectation: Both additions preserve alpha, destination dtype and the native rounding order.
    """
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device_id)
    device = f"npu:{device_id}"
    data = np.random.RandomState(5432).standard_normal(5432).astype(np.float32)
    grad = msa.from_numpy(data.copy()).to(device)
    buf = msa.from_numpy(data[::-1].copy()).to(device)
    momentum = torch._foreach_add([grad], [buf], alpha=0.95)  # pylint: disable=protected-access
    assert isinstance(momentum, tuple) and len(momentum) == 1
    expected = torch.add(grad, buf, alpha=0.95)
    np.testing.assert_array_equal(momentum[0].asnumpy().view(np.uint32), expected.asnumpy().view(np.uint32))
    np.testing.assert_array_equal(grad.asnumpy(), data)

    update = buf.to(msa.bfloat16)
    params = [grad]
    reference = grad.clone().add_(update.float(), alpha=-0.001)
    result = torch._foreach_add_(params, [update], alpha=-0.001)  # pylint: disable=protected-access
    assert result is params and result[0] is grad and grad.dtype == msa.float32
    np.testing.assert_array_equal(grad.asnumpy().view(np.uint32), reference.asnumpy().view(np.uint32))
