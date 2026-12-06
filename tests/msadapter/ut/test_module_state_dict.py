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
"""Regression coverage for Module state export without implicit device conversion."""

from collections import OrderedDict
import io
import unittest

import numpy as np

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


class LayoutTensor(msa.nn.Parameter):
    """Registered parameter subclass with a layout-preserving detach, without communication."""

    def __new__(cls, local_tensor, layout):
        result = msa.Tensor._make_subclass(cls, local_tensor)
        result.local_tensor = local_tensor
        result.shard_layout = layout
        return result

    def __init__(self, local_tensor, layout):
        # Construction is performed by _make_subclass in __new__.
        pass

    def detach(self):
        """Preserve the subclass metadata while detaching the local tensor."""
        return LayoutTensor(self.local_tensor.detach(), self.shard_layout)


class ExtraStateModule(msa.nn.Module):
    """Module with non-tensor state to check the existing recursive export path."""

    def __init__(self):
        super().__init__()
        self.marker = "state-dict"

    def get_extra_state(self):
        """Return the serializable marker."""
        return self.marker

    def set_extra_state(self, state):
        """Restore the marker from serialized state."""
        self.marker = state


class TestModuleStateDict(unittest.TestCase):
    """Check export identity, autograd, device and subclass contracts on CPU."""

    @classmethod
    def setUpClass(cls):
        ms.set_device("CPU")
        ms.set_context(mode=ms.PYNATIVE_MODE)

    @staticmethod
    def make_module():
        """Build a module with a trainable parameter and persistent buffer."""
        module = msa.nn.Module()
        module.weight = msa.nn.Parameter(msa.tensor([1.0, 2.0]))
        module.register_buffer("running", msa.tensor([3.0, 4.0], requires_grad=True))
        return module

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
    def test_keep_vars_controls_parameters_and_buffers(self):
        """
        Feature: Module state_dict autograd contract.
        Description: Export a parameter and a grad-enabled persistent buffer with both keep_vars settings.
        Expectation: Default values detach; keep_vars preserves identity and gradients without changing the source.
        """
        module = self.make_module()
        detached = module.state_dict()
        retained = module.state_dict(keep_vars=True)
        for name in ("weight", "running"):
            source = getattr(module, name)
            self.assertIs(retained[name], source)
            self.assertIsNot(detached[name], source)
            self.assertFalse(detached[name].requires_grad)
            self.assertTrue(source.requires_grad)
            self.assertEqual(detached[name].device, source.device)
            np.testing.assert_array_equal(detached[name].asnumpy(), source.asnumpy())

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
    def test_detached_state_shares_storage(self):
        """
        Feature: Shallow module state export.
        Description: Mutate the parameter and persistent buffer after exporting detached state.
        Expectation: Exported values see the changes instead of retaining CPU copies.
        """
        module = self.make_module()
        state = module.state_dict()
        with msa.no_grad():
            module.weight.copy_(msa.tensor([5.0, 6.0]))
            module.running.copy_(msa.tensor([7.0, 8.0]))
        np.testing.assert_array_equal(state["weight"].asnumpy(), [5.0, 6.0])
        np.testing.assert_array_equal(state["running"].asnumpy(), [7.0, 8.0])

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
    def test_recursive_shared_and_filtered_state(self):
        """
        Feature: Recursive module state export.
        Description: Export shared parameters, None entries, nonpersistent buffers and extra state with a prefix.
        Expectation: Keys, shared identity, destination and extra state remain correct.
        """
        module = ExtraStateModule()
        module.add_module("child", self.make_module())
        module.register_parameter("alias", module.child.weight)
        module.register_parameter("missing", None)
        module.register_buffer("missing_buffer", None)
        module.register_buffer("temporary", msa.tensor([9.0]), persistent=False)
        destination = OrderedDict()
        state = module.state_dict(destination=destination, prefix="model.", keep_vars=True)
        self.assertIs(state, destination)
        self.assertEqual(set(state), {"model.alias", "model._extra_state", "model.child.weight", "model.child.running"})
        self.assertIs(state["model.alias"], state["model.child.weight"])
        self.assertEqual(state["model._extra_state"], "state-dict")

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
    def test_meta_state_stays_on_meta(self):
        """
        Feature: Meta module state export.
        Description: Export a real meta parameter and buffer with keep_vars disabled and enabled.
        Expectation: State retains the meta device and shapes without trying to copy data to CPU.
        """
        module = msa.nn.Module()
        module.weight = msa.nn.Parameter(msa.empty((2, 3), device="meta"))
        module.register_buffer("running", msa.empty((3,), device="meta"))
        for keep_vars in (False, True):
            with self.subTest(keep_vars=keep_vars):
                state = module.state_dict(keep_vars=keep_vars)
                for name, shape in (("weight", (2, 3)), ("running", (3,))):
                    self.assertEqual(state[name].device.type, "meta")
                    self.assertEqual(tuple(state[name].shape), shape)
                    if keep_vars:
                        self.assertIs(state[name], getattr(module, name))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
    def test_tensor_subclass_preserves_layout(self):
        """
        Feature: Module state export of layout-aware tensor subclasses.
        Description: Export distinct local shards through subclass detach without initializing communication.
        Expectation: Both parameters and buffers preserve subclass, layout and local values for both keep_vars modes.
        """
        for shard in ([1.0, 2.0], [3.0, 4.0]):
            module = msa.nn.Module()
            layout = ("mesh", "shard-0", (4,))
            parameter = LayoutTensor(msa.tensor(shard, requires_grad=True), layout)
            module.register_parameter("weight", parameter)
            module.register_buffer("running", LayoutTensor(msa.tensor(shard, requires_grad=True), layout))
            for keep_vars in (False, True):
                with self.subTest(shard=shard, keep_vars=keep_vars):
                    state = module.state_dict(keep_vars=keep_vars)
                    for name in ("weight", "running"):
                        self.assertIsInstance(state[name], LayoutTensor)
                        self.assertEqual(state[name].shard_layout, layout)
                        np.testing.assert_array_equal(state[name].local_tensor.asnumpy(), shard)
                        if keep_vars:
                            self.assertIs(state[name], getattr(module, name))
                        else:
                            self.assertFalse(state[name].local_tensor.requires_grad)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
    def test_state_serialization_and_load(self):
        """
        Feature: State dictionary serialization and loading.
        Description: Save exported state to a binary stream, load it and restore a new module.
        Expectation: Persistent values round-trip and strict loading has no missing or unexpected keys.
        """
        module = self.make_module()
        stream = io.BytesIO()
        msa.save(module.state_dict(), stream)
        stream.seek(0)
        state = msa.load(stream, weights_only=True)
        target = self.make_module()
        with msa.no_grad():
            target.weight.fill_(0)
            target.running.fill_(0)
        result = target.load_state_dict(state)
        self.assertFalse(result.missing_keys)
        self.assertFalse(result.unexpected_keys)
        for name in ("weight", "running"):
            np.testing.assert_array_equal(getattr(target, name).asnumpy(), getattr(module, name).asnumpy())
