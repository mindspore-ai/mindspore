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
"""Check the torch_npu MoE token permutation bridge."""

from unittest.mock import patch

import mindspore as ms
import msadapter  # pylint: disable=unused-import  # Install the torch_npu proxy before importing it.
import torch_npu


def test_token_permute_forwards_arguments_and_results():
    """
    Feature: torch_npu token permutation.
    Description: Call the proxy with default and explicit output options.
    Expectation: The native operator receives the original arguments and its return tuple is preserved.
    """
    tokens, indices = object(), object()
    outputs = (object(), object())
    with patch.object(ms.mint.npu, "npu_moe_token_permute", return_value=outputs) as native:
        assert torch_npu.npu_moe_token_permute(tokens, indices) is outputs
        native.assert_called_once_with(tokens, indices, None, False)
        native.reset_mock()
        assert torch_npu.npu_moe_token_permute(tokens, indices, num_out_tokens=5, padded_mode=True) is outputs
        native.assert_called_once_with(tokens, indices, 5, True)
