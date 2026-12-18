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
"""Regression coverage for public module load pre-hooks."""

import pytest

from tests.mark_utils import arg_mark

from mindspore import msadapter as msa


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_load_pre_hook_with_module():
    """
    Feature: Module load pre-hooks.
    Description: Consume an extra key on a nested module during strict loading.
    Expectation: The public hook receives the child and prefix until its handle is removed.
    """
    parent = msa.nn.Module()
    parent.child = msa.nn.Module()
    calls = []

    def consume(module, state, prefix, metadata, strict, missing, unexpected, errors):
        assert module is parent.child and isinstance(metadata, dict)
        assert strict and not missing and not unexpected and not errors
        calls.append((prefix, state.pop(prefix + "tag")))

    handle = parent.child.register_load_state_dict_pre_hook(consume)
    parent.load_state_dict({"child.tag": 1}, strict=True)
    assert calls == [("child.", 1)]
    handle.remove()
    with pytest.raises(RuntimeError, match=r"child\.tag"):
        parent.load_state_dict({"child.tag": 1}, strict=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_load_pre_hook_signatures():
    """
    Feature: Public and private load pre-hook signatures.
    Description: Register both hooks with default arguments on the same module.
    Expectation: Only the public hook receives the module before the seven common arguments.
    """
    layer = msa.nn.Module()
    calls = []
    layer.register_load_state_dict_pre_hook(lambda *args: calls.append(args))
    # Compare against the private registration API, which defaults to with_module=False.
    layer._register_load_state_dict_pre_hook(lambda *args: calls.append(args))  # pylint: disable=protected-access
    layer.load_state_dict({})
    public, private = calls
    assert len(private) == 7
    assert public[0] is layer
    assert public[1:] == private
