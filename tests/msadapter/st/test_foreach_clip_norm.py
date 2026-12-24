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
"""Ascend checks for the clipping path through the torch proxy."""
import os

import numpy as np
import pytest

from tests.mark_utils import arg_mark
import mindspore as ms
from mindspore import msadapter as msa
# Import torch only after the adapter installs the proxy.
import torch  # pylint: disable=wrong-import-order
from torch.utils import _foreach_utils as helpers  # pylint: disable=wrong-import-order


@pytest.mark.skipif(not all(hasattr(ms.mint, name) for name in ("_foreach_norm", "_foreach_mul_")),
                    reason="Requires native mint foreach norm and scaling")
@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_foreach_clip_norm():
    """
    Feature: Batched gradient norms and scaling.
    Description: Use the grouping and support checks imported by HyperParallel.
    Expectation: The proxy preserves the native scalar bits, order and in-place updates.
    """
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device_id)
    sizes = (167936, 180224)
    grads = [msa.from_numpy(np.random.RandomState(n).standard_normal(n).astype(np.float32)).to(f"npu:{device_id}")
             for n in sizes]
    # Exercise the underscored foreach APIs used by HyperParallel directly.
    # pylint: disable=protected-access
    groups = helpers._group_tensors_by_device_and_dtype([grads])
    assert len(groups) == 1
    (device, _), ([batch], _) = next(iter(groups.items()))
    assert helpers._has_foreach_support(batch, device)
    norms = torch._foreach_norm(batch, 2.0)
    expected = ms.mint._foreach_norm(grads, 2.0)
    assert len(norms) == len(grads)
    for actual, reference in zip(norms, expected):
        assert actual.shape == () and actual.dtype == msa.float32
        np.testing.assert_array_equal(actual.asnumpy().view(np.uint32), reference.asnumpy().view(np.uint32))
    before = [grad.asnumpy().copy() for grad in grads]
    torch._foreach_mul_(batch, norms[0] / (2 * norms[0]))
    for grad, original in zip(grads, before):
        np.testing.assert_array_equal(grad.asnumpy(), original * 0.5)
