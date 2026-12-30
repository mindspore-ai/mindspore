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
"""Registered buffer lookup without device computation or in-place initialization."""

import unittest

import numpy as np
import mindspore as ms
from mindspore import msadapter as msa


class TestModuleGetBuffer(unittest.TestCase):
    """Check registered names, identity, persistence and live lookup."""

    @classmethod
    def setUpClass(cls):
        ms.set_device('CPU')
        ms.set_context(mode=ms.PYNATIVE_MODE)

    def test_buffer_assignment_and_persistence(self):
        """
        Feature: Automatic registration of nn.Buffer attributes.
        Description: Assign temporary and persistent buffers, then replace them with tensors and buffers.
        Expectation: Only buffers are registered and only persistent ones enter the state dict.
        """
        module = msa.nn.Module()
        module.plain = msa.tensor([1.])
        positions = msa.nn.Buffer(module.plain, persistent=False)
        module.positions = positions
        module.scale = msa.nn.Buffer(msa.tensor([2.]))
        self.assertEqual(set(dict(module.named_buffers())), {'positions', 'scale'})
        self.assertIs(module.get_buffer('positions'), positions)
        self.assertEqual(set(module.state_dict()), {'scale'})
        self.assertFalse(list(module.parameters()))

        replacement = msa.tensor([3.])
        module.positions = replacement
        self.assertIs(module.get_buffer('positions'), replacement)
        self.assertNotIn('positions', module.state_dict())
        module.positions = msa.nn.Buffer(module.positions)
        module.scale = msa.nn.Buffer(module.scale, persistent=False)
        self.assertEqual(set(module.state_dict()), {'positions'})
        self.assertIs(module.state_dict(keep_vars=True)['positions'], module.positions)

    def test_root_nested_and_shared_buffers(self):
        """
        Feature: Registered buffer lookup by qualified name.
        Description: Query root, nested, numeric module paths and aliases of the same buffer.
        Expectation: All names return the original object without changing metadata or values.
        """
        root = msa.nn.Module()
        root.child = msa.nn.Module()
        root.alias_child = root.child
        root.layers = msa.nn.ModuleList([msa.nn.Module()])
        value = msa.Tensor(np.array([1., 2.], dtype=np.float32), requires_grad=True)
        root.register_buffer('running', value)
        root.child.register_buffer('running', value)
        root.layers[0].register_buffer('running', value)
        for name in ('running', 'child.running', 'alias_child.running', 'layers.0.running'):
            with self.subTest(name=name):
                self.assertIs(root.get_buffer(name), value)
        self.assertTrue(value.requires_grad)
        self.assertEqual(value.dtype, msa.float32)
        self.assertEqual(value.device.type, 'cpu')
        np.testing.assert_array_equal(value.asnumpy(), [1., 2.])

    def test_none_nonpersistent_and_native_buffers(self):
        """
        Feature: Buffer lookup is independent of state_dict filtering.
        Description: Register None, persistent and non-persistent native MindSpore tensors.
        Expectation: Lookup preserves identity and does not change persistent state keys or registration.
        """
        root = msa.nn.Module()
        root.child = msa.nn.Module()
        value = ms.Tensor(np.array([3.], dtype=np.float32))
        root.register_buffer('saved', value)
        root.register_buffer('unset', None)
        root.child.register_buffer('temporary', value, persistent=False)
        root.child.register_buffer('unset', None, persistent=False)
        state_before = root.state_dict(keep_vars=True)
        for name, expected in (('saved', value), ('unset', None), ('child.temporary', value), ('child.unset', None)):
            with self.subTest(name=name):
                self.assertIs(root.get_buffer(name), expected)
        self.assertEqual(set(state_before), {'saved'})
        self.assertEqual(set(root.state_dict(keep_vars=True)), {'saved'})
        self.assertIs(root.state_dict(keep_vars=True)['saved'], value)

    def test_invalid_paths_and_nonbuffers(self):
        """
        Feature: Only registered buffers can be queried.
        Description: Query parameters, ordinary attributes, modules, absent names and invalid intermediate paths.
        Expectation: Each invalid query raises AttributeError instead of returning a non-buffer.
        """
        root = msa.nn.Module()
        root.child = msa.nn.Module()
        value = msa.Tensor(np.array([1.], dtype=np.float32))
        root.register_buffer('buffer', value)
        root.attr = value
        root.child.weight = msa.nn.Parameter(value, requires_grad=False)
        # A successful lookup prevents a missing method from satisfying the error checks below.
        self.assertIs(root.get_buffer('buffer'), value)
        for name in ('', 'missing', 'child.missing', 'child.weight', 'attr', 'child',
                     'attr.x', 'buffer.x', 'child.', 'child..buffer', 'missing.buffer'):
            with self.subTest(name=name):
                with self.assertRaises(AttributeError):
                    root.get_buffer(name)
        self.assertIs(root.get_parameter('child.weight'), root.child.weight)
        self.assertIs(root.get_submodule('child'), root.child)

    def test_lookup_tracks_replacement_and_deletion(self):
        """
        Feature: Buffer lookup reflects current module registration.
        Description: Replace a buffer, register it as None, re-register it and then delete it.
        Expectation: Lookup returns the current object or None and raises after deletion, without caching stale values.
        """
        root = msa.nn.Module()
        first = msa.Tensor(np.array([1.], dtype=np.float32))
        second = msa.Tensor(np.array([2.], dtype=np.float32))
        root.register_buffer('buffer', first)
        self.assertIs(root.get_buffer('buffer'), first)
        root.buffer = second
        self.assertIs(root.get_buffer('buffer'), second)
        root.buffer = None
        self.assertIsNone(root.get_buffer('buffer'))
        root.register_buffer('buffer', first, persistent=False)
        self.assertIs(root.get_buffer('buffer'), first)
        self.assertNotIn('buffer', root.state_dict())
        del root.buffer
        with self.assertRaisesRegex(AttributeError, 'has no attribute `buffer`'):
            root.get_buffer('buffer')


if __name__ == "__main__":
    unittest.main()
