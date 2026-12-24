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
"""Check the foreach helpers imported by gradient clipping."""

# The underscored torch.utils._foreach_utils helpers are the compatibility API under test.
# pylint: disable=protected-access

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from mindspore import msadapter as msa
# The adapter must install the proxy before torch.utils is imported.
from torch.utils import _foreach_utils as helpers  # pylint: disable=wrong-import-order


def test_group_aligned_tensors():
    """
    Feature: Group tensors for gradient clipping.
    Description: Interleave dtypes and devices with optional entries and an empty companion list.
    Expectation: Tensor references, original positions and paired entries stay aligned.
    """
    first, second, third, last = [
        SimpleNamespace(device=dev, dtype=dtype)
        for dev, dtype in (("npu:0", "float32"), ("npu:0", "float16"), ("npu:1", "float32"), ("npu:0", "float32"))
    ]
    values = [first, second, third, last]
    paired = [None, second, third, first]
    groups = helpers._group_tensors_by_device_and_dtype([values, paired, []], with_indices=True)
    assert len(groups) == 3
    (items, others, empty), indices = groups[("npu:0", "float32")]
    assert indices == [0, 3] and items[0] is first and items[1] is last
    assert others == [None, first] and not empty
    groups = helpers._group_tensors_by_device_and_dtype([values])
    assert all(not indices for _, indices in groups.values())


@pytest.mark.parametrize("inputs", [[], [[]], [[None]], [[1, 2], [3]]])
def test_invalid_groups(inputs):
    """
    Feature: Foreach input validation.
    Description: Supply an empty or missing primary list or mismatched lengths.
    Expectation: Invalid groups are rejected before dispatch.
    """
    with pytest.raises(RuntimeError):
        helpers._group_tensors_by_device_and_dtype(inputs)


def test_foreach_capability():
    """
    Feature: Foreach support for registered tensors.
    Description: Probe a partial runtime, an unsupported device and a registered tensor type.
    Expectation: Only a complete clipping implementation opts in.
    """
    device = SimpleNamespace(type="npu")
    with patch.object(helpers, "mint", SimpleNamespace(_foreach_norm=object())) as backend:
        assert not helpers._device_has_foreach_support(device)
        backend._foreach_mul_ = object()
        assert helpers._device_has_foreach_support(device)
        assert not helpers._device_has_foreach_support(SimpleNamespace(type="meta"))
        assert not helpers._has_foreach_support([object()], device)
        with patch.object(helpers, "_foreach_supported_types", [msa.Tensor, object]):
            assert helpers._has_foreach_support([None, object()], device)


def test_installed_clip_capability():
    """
    Feature: Gradient clipping on builds with different native operator sets.
    Description: Inspect the adapter exports and capability check without launching kernels.
    Expectation: Only the available native operations are exposed and partial builds stay on the slow path.
    """
    names = ("_foreach_norm", "_foreach_mul_")
    for name in names:
        assert hasattr(msa, name) == hasattr(helpers.mint, name)
        if hasattr(msa, name):
            assert getattr(msa, name) is getattr(helpers.mint, name)
    expected = all(hasattr(helpers.mint, name) for name in names)
    assert helpers._device_has_foreach_support(SimpleNamespace(type="npu")) == expected
