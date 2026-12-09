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
"""Adapter as_strided delegates view semantics to the native implementation."""
from unittest.mock import patch
import pytest
import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("offset", [None, 0, 3])
def test_as_strided_forwarding(offset):
    """
    Feature: Native view forwarding.
    Description: Preserve source identity, geometry, offset and result identity.
    Expectation: No gather, reshape or result copy is introduced by the Adapter.
    """
    source, expected = object(), object()
    size, stride = (2, 3), (1, 2)
    with patch.object(ms.mint, "as_strided", return_value=expected, create=True) as native:
        assert msa.as_strided(input=source, size=size, stride=stride, storage_offset=offset) is expected
        native.assert_called_once_with(source, size, stride, offset)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_as_strided_native_error():
    """
    Feature: Native view bounds validation.
    Description: Propagate native validation errors unchanged.
    Expectation: Invalid views do not fall back to a gather copy.
    """
    failure = RuntimeError("storage bounds exceeded")
    with patch.object(ms.mint, "as_strided", side_effect=failure, create=True):
        with pytest.raises(RuntimeError, match="storage bounds exceeded") as caught:
            msa.as_strided(object(), (2,), (1,), 99)
    assert caught.value is failure
