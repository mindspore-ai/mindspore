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
"""Regression coverage for nn.Module.register_forward_hook always_call."""

import pytest

from tests.mark_utils import arg_mark

from mindspore import msadapter as msa


class _BoomModule(msa.nn.Module):
    """Module whose forward raises, for always_call exception coverage."""

    def forward(self, value, **kwargs):
        """Raise after the pre-forward stage to exercise the exception path."""
        del kwargs
        raise RuntimeError("forward failed")


class _DoubleModule(msa.nn.Module):
    """Module returning twice its input, for the successful forward path."""

    def forward(self, value):
        """Return the doubled input."""
        return value * 2


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_forward_hook_always_call_runs_on_success():
    """
    Feature: forward hook always_call registration.
    Description: Register a hook with always_call=True on a successful module.
    Expectation: The keyword is accepted and the hook runs once with the output.
    """
    module = _DoubleModule()
    calls = []

    def hook(mod, args, output):
        calls.append((mod, args, output))

    handle = module.register_forward_hook(hook, always_call=True)
    assert module(3) == 6
    assert len(calls) == 1
    assert calls[0][0] is module
    assert calls[0][1] == (3,)
    assert calls[0][2] == 6
    handle.remove()
    assert module(4) == 8
    assert len(calls) == 1


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_forward_hook_always_call_runs_when_forward_raises():
    """
    Feature: forward hook always_call exception path.
    Description: Raise inside forward while an always_call hook is registered.
    Expectation: The hook still runs with output None and the original error propagates.
    """
    module = _BoomModule()
    calls = []

    def hook(mod, args, output):
        calls.append((mod, args, output))

    module.register_forward_hook(hook, always_call=True)
    with pytest.raises(RuntimeError, match="forward failed"):
        module(5)
    assert len(calls) == 1
    assert calls[0][0] is module
    assert calls[0][1] == (5,)
    assert calls[0][2] is None


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_forward_hook_without_always_call_skips_on_error():
    """
    Feature: forward hook default exception behavior.
    Description: Raise inside forward with a default forward hook registered.
    Expectation: The hook is not called and the original error propagates.
    """
    module = _BoomModule()
    calls = []

    def hook(mod, args, output):
        calls.append((mod, args, output))

    module.register_forward_hook(hook)
    with pytest.raises(RuntimeError, match="forward failed"):
        module(5)
    assert not calls


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_forward_hook_always_call_with_kwargs():
    """
    Feature: forward hook always_call with keyword arguments.
    Description: Combine with_kwargs and always_call on a failing forward.
    Expectation: The hook receives the keyword arguments and output None.
    """
    module = _BoomModule()
    calls = []

    def hook(mod, args, kwargs, output):
        calls.append((mod, args, kwargs, output))

    module.register_forward_hook(hook, with_kwargs=True, always_call=True)
    with pytest.raises(RuntimeError, match="forward failed"):
        module(5, extra="value")
    assert calls == [(module, (5,), {"extra": "value"}, None)]
