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
"""Contracts for the autograd context exposed through the Torch proxy."""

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


def test_custom_bwd_uses_forward_autocast():
    """
    Feature: AMP state on a custom autograd context.
    Description: Call backward outside the NPU BF16 forward scope.
    Expectation: Backward sees the forward state and restores the caller's state on exit.
    """
    def state():
        return torch.is_autocast_enabled("npu"), torch.get_autocast_dtype("npu")

    @torch.amp.custom_fwd(device_type="npu")
    def forward(ctx):
        ctx.forward_state = state()

    @torch.amp.custom_bwd(device_type="npu")
    def backward(ctx):
        assert state() == ctx.forward_state

    context = torch.autograd.function.FunctionCtx()
    with torch.autocast("npu", enabled=False, dtype=torch.float16):
        with torch.autocast("npu", dtype=torch.bfloat16):
            forward(context)
        backward(context)
        assert state() == (False, torch.float16)
