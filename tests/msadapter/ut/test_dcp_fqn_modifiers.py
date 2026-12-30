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
"""Verify DCP state name resolution and transparent wrappers."""

import gc
import weakref

import pytest
from tests.mark_utils import arg_mark

import mindspore as ms
from mindspore import msadapter as msa
from mindspore.msadapter.distributed.checkpoint import state_dict as api
from mindspore.msadapter.distributed.utils import _replace_by_prefix


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_fqn_resolution_releases_models():
    """
    Feature: Distributed checkpoint state names.
    Description: Resolve the same parameter paths on successive models.
    Expectation: Name resolution preserves both paths and releases discarded models.
    """
    class Model:
        weight = object()

    refs = []
    for _ in range(32):
        model = Model()
        model.child = Model()
        refs.append(weakref.ref(model))
        assert api._get_fqns(model, "weight") == {"weight"}
        assert api._get_fqns(model, "child.weight") == {"child.weight"}
    del model
    gc.collect()
    assert all(ref() is None for ref in refs)


class _Wrapper(msa.nn.Module):
    """Model HP's transparent parameter traversal and optional checkpoint hooks."""

    child_name = "child"

    def __init__(self, *fields, with_hooks=True):
        super().__init__()
        self.fields = fields
        self.child = msa.nn.Module()
        if with_hooks:
            self._register_state_dict_hook(self._strip_prefix)
            self.register_load_state_dict_pre_hook(self._restore_prefix)

    def _fqn_modifiers(self):
        return {name: self.child_name for name in self.fields}

    def named_modules(self, memo=None, prefix="", remove_duplicate=True):
        """Expose the wrapped module under the public path."""
        yield from self.child.named_modules(memo, prefix, remove_duplicate)

    @staticmethod
    def _strip_prefix(module, state, prefix, *_args):
        _replace_by_prefix(state, prefix + module.child_name + ".", prefix)

    @staticmethod
    def _restore_prefix(module, state, prefix, *_args):
        _replace_by_prefix(state, prefix, prefix + module.child_name + ".")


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
    model.block = _Wrapper("layer", "other")
    model.block.child.layer = _Wrapper("weight", "bias")
    param = msa.nn.Parameter(msa.ones(1))
    model.block.child.layer.child.weight = param
    model.visible = msa.nn.Module()
    model.visible.child = msa.nn.Module()
    model.visible.child.weight = msa.nn.Parameter(msa.ones(1))
    model.block.child.layer.child.bias = msa.nn.Parameter(msa.ones(1))
    model.block.child.other = msa.nn.Module()
    model.block.child.other.weight = msa.nn.Parameter(msa.ones(1))
    assert set(api.get_model_state_dict(model)) == {
        "block.layer.weight", "block.layer.bias", "block.other.weight", "visible.child.weight"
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
@pytest.mark.parametrize("hooks", ["none", "observe", "paired"])
def test_wrapper_model_state_restore(hooks):
    """
    Feature: Distributed checkpoint wrapper paths.
    Description: Compare a plain wrapper, a read-only load hook and paired prefix hooks.
    Expectation: DCP preserves the module's saved keys and the child receives its extra state.
    """
    class Stateful(msa.nn.Module):
        def get_extra_state(self):
            return self.value

        def set_extra_state(self, state):
            self.value = state

    observed = []

    def observe(module, state, *_args):
        assert module is model
        observed.append(list(state))

    model = _Wrapper("_extra_state", with_hooks=hooks == "paired")
    model.child = Stateful()
    model.child.value = 37
    saved = api.get_model_state_dict(model)
    key = "_extra_state" if hooks == "paired" else "child._extra_state"
    if hooks == "observe":
        model.register_load_state_dict_pre_hook(observe)
    model.child.value = 0
    api.set_model_state_dict(model, saved.copy())
    assert saved == {key: 37}
    assert model.child.value == 37
    if hooks == "observe":
        assert observed == [[key]]
