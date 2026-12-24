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
"""Device-only checks for Module.to_empty without hardware initialization."""

import pytest
from mindspore import msadapter as msa


def test_to_empty_meta_recursion_and_restore():
    """
    Feature: Module.to_empty recursion and device lifetime.
    Description: Move a CPU module to meta first locally and then recursively.
    Expectation: Only selected state is converted, and the active device is restored.
    """
    with msa.device("cpu"):
        root = msa.nn.Module()
        root.child = msa.nn.Module()
        root.weight = msa.nn.Parameter(msa.empty(2, 3))
        root.child.register_buffer("counter", msa.empty(2, dtype=msa.int64))
        with pytest.raises(TypeError):
            root.to_empty("meta")
        assert root.to_empty(device="meta", recurse=False) is root
        assert root.weight.is_meta and root.weight.requires_grad
        assert root.child.counter.device.type == "cpu"
        root.to_empty(device="meta")
        assert root.child.counter.is_meta and root.child.counter.dtype == msa.int64
        assert msa.empty(1).device.type == "cpu"
