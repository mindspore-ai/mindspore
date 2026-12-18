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
"""Regression coverage for module state export hooks."""

from tests.mark_utils import arg_mark

from mindspore import msadapter as msa


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_export_hook_order_and_removal():
    """
    Feature: Module state export hooks.
    Description: Modify and replace the destination, then remove both registrations.
    Expectation: Hooks run in order with the requested prefix and can be removed independently.
    """
    layer = msa.nn.Module()
    other = msa.nn.Module()

    def add_tag(module, state, prefix, metadata):
        assert module is layer and isinstance(metadata, dict)
        state[prefix + "tag"] = 1

    def replace(module, state, prefix, metadata):
        assert module is layer and isinstance(metadata, dict)
        return {"result": state[prefix + "tag"]}

    # The compatibility entry point under test is intentionally private.
    first = layer._register_state_dict_hook(add_tag)  # pylint: disable=protected-access
    second = layer._register_state_dict_hook(replace)  # pylint: disable=protected-access
    assert other.state_dict(prefix="child.") == {}
    assert layer.state_dict(prefix="child.") == {"result": 1}
    second.remove()
    assert layer.state_dict(prefix="child.") == {"child.tag": 1}
    first.remove()
    assert layer.state_dict() == {}
