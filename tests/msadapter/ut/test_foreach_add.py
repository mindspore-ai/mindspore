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
"""Verify that the proxy exports only supported native foreach additions."""

import pytest

import mindspore as ms
from mindspore import msadapter as msa
import torch  # pylint: disable=wrong-import-order  # The adapter installs the torch proxy.


@pytest.mark.parametrize("name", ["_foreach_add", "_foreach_add_"])
def test_foreach_add_export(name):
    """
    Feature: Scaled foreach addition dispatch.
    Description: Compare the proxy and adapter entry points with the installed native implementation.
    Expectation: No emulation is advertised for a missing operation and no wrapper splits the addition.
    """
    assert hasattr(torch, name) == hasattr(ms.mint, name)
    assert hasattr(msa, name) == hasattr(ms.mint, name)
    if hasattr(ms.mint, name):
        assert getattr(torch, name) is getattr(ms.mint, name)
        assert getattr(msa, name) is getattr(ms.mint, name)
