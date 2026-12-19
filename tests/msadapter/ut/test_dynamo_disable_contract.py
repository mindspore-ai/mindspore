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
"""Contract test for the Torch dynamo disable names in MSAdapter."""

# These tests deliberately probe private torch/msadapter symbols.
# pylint: disable=protected-access

from mindspore import msadapter  # noqa: F401  # pylint: disable=unused-import

import torch


def test_disable_names_run_function_unchanged():
    """
    Feature: Dynamo disable name parity.
    Description: Reach disable through both Torch names, as HyperParallel does.
    Expectation: Each name yields a callable that passes the arguments through unchanged.
    """
    def fn(value, *, step=1):
        return value + step

    assert torch._dynamo.disable(fn, recursive=True)(2, step=3) == 5
    assert torch._disable_dynamo(fn)(2, step=3) == 5
