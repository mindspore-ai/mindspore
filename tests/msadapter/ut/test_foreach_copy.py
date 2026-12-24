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
"""Verify the native batch copy entry through both Adapter namespaces."""

import mindspore as ms
from mindspore import msadapter as msa
import torch  # pylint: disable=wrong-import-order  # Activate the Adapter proxy before importing torch.


def test_foreach_copy_export():
    """
    Feature: Native foreach copy dispatch.
    Description: Resolve the in-place batch copy through the Adapter and the torch proxy.
    Expectation: Both paths expose the same native operation, without a per-tensor loop.
    """
    # pylint: disable=protected-access
    assert msa._foreach_copy_ is ms.mint._foreach_copy_
    assert torch._foreach_copy_ is ms.mint._foreach_copy_
