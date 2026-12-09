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
"""Contract test for the torch.autograd.function.FunctionCtx name in MSAdapter."""

from mindspore import msadapter  # noqa: F401  # pylint: disable=unused-import
from mindspore.common._grad_function import _Function

import torch


def test_functionctx_annotation_resolves():
    """
    Feature: autograd FunctionCtx name parity.
    Description: Annotate a ctx parameter through the torch proxy, as HyperParallel does.
    Expectation: The annotation evaluates at definition time and binds to MindSpore's ctx class.
    """
    def forward(ctx: torch.autograd.function.FunctionCtx):
        """Annotation is evaluated when this def statement runs."""
        return ctx

    assert forward.__annotations__["ctx"] is _Function
