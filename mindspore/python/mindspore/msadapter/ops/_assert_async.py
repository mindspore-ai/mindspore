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
"""PyTorch-compatible synchronous ``_assert_async`` helper."""

# The public argument name intentionally mirrors PyTorch.
# pylint: disable=redefined-builtin,redefined-outer-name
import mindspore


def _assert_async(input, assert_msg=None):
    """Assert that a single-element tensor is truthy, matching ``torch._assert_async``."""
    if not isinstance(input, mindspore.Tensor):
        raise TypeError(f"_assert_async(): argument 'input' must be Tensor, not {type(input).__name__}")
    if assert_msg is not None and not isinstance(assert_msg, str):
        raise TypeError(
            f"_assert_async(): argument 'assert_msg' must be str, not {type(assert_msg).__name__}")
    numel = input.numel()
    if numel == 0:
        raise RuntimeError("Boolean value of Tensor with no values is ambiguous")
    if numel > 1:
        raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")
    if bool(input.item()):
        return None
    if assert_msg is None:
        raise RuntimeError("Expected Tensor with single nonzero value, but got zero")
    if assert_msg == "":
        raise RuntimeError("Assertion is failed")
    raise RuntimeError(assert_msg)
