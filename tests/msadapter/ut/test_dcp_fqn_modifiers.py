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
"""Verify DCP state names declared by transparent wrappers."""

import pytest
from tests.mark_utils import arg_mark

import mindspore as ms
from mindspore import msadapter as msa
from mindspore.msadapter.distributed.checkpoint import state_dict as api


class _Wrapper(msa.nn.Module):
    def __init__(self, field):
        super().__init__()
        self.field = field
        self.child = msa.nn.Module()

    def _fqn_modifiers(self):
        return {self.field: "child"}


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("flatten", [True, False])
def test_nested_wrapper_optimizer_keys(flatten):
    """
    Feature: Distributed checkpoint state names.
    Description: Resolve nested transparent wrappers alongside a regular child with the same name.
    Expectation: Optimizer state loads by public name and ordinary module paths stay intact.
    """
    ms.set_device("CPU")
    model = msa.nn.Module()
    model.block = _Wrapper("layer")
    model.block.child.layer = _Wrapper("weight")
    param = msa.nn.Parameter(msa.ones(1))
    model.block.child.layer.child.weight = param
    model.visible = msa.nn.Module()
    model.visible.child = msa.nn.Module()
    model.visible.child.weight = msa.nn.Parameter(msa.ones(1))
    model.block.child.layer.child.bias = msa.nn.Parameter(msa.ones(1))
    model.block.child.other = msa.nn.Module()
    model.block.child.other.weight = msa.nn.Parameter(msa.ones(1))
    assert set(api.get_model_state_dict(model)) == {
        "block.layer.weight", "block.layer.child.bias", "block.child.other.weight", "visible.child.weight"
    }

    options = api.StateDictOptions(flatten_optimizer_state_dict=flatten)
    optimizer = msa.optim.Optimizer([param], {})
    optimizer.state[param]["exp_avg"] = 7
    saved = api.get_optimizer_state_dict(model, optimizer, options=options)
    if flatten:
        assert saved["state.block.layer.weight.exp_avg"] == 7
    else:
        assert saved["state"]["block.layer.weight"]["exp_avg"] == 7
        assert saved["param_groups"][0]["params"] == ["block.layer.weight"]

    restored = msa.optim.Optimizer([param], {})
    restored.state[param]["exp_avg"] = 0
    api.set_optimizer_state_dict(model, restored, saved, options=options)
    assert restored.state[param]["exp_avg"] == 7


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("with_hook", [False, True])
def test_wrapper_model_state_restore(with_hook):
    """
    Feature: Distributed checkpoint wrapper paths.
    Description: Restore extra state with and without a hook that adds the physical prefix.
    Expectation: The prefix is restored exactly once and the child receives the saved value.
    """
    class Stateful(msa.nn.Module):
        def get_extra_state(self):
            return self.value

        def set_extra_state(self, state):
            self.value = state

    def restore_prefix(state, prefix, *_args):
        state[prefix + "child._extra_state"] = state.pop(prefix + "_extra_state")

    model = _Wrapper("_extra_state")
    model.child = Stateful()
    model.child.value = 37
    if with_hook:
        # Use the existing private registration API, independent of the public hook PR.
        model._register_load_state_dict_pre_hook(restore_prefix)  # pylint: disable=protected-access
    saved = api.get_model_state_dict(model)
    assert saved == {"_extra_state": 37}
    model.child.value = 0
    api.set_model_state_dict(model, saved)
    assert model.child.value == 37
