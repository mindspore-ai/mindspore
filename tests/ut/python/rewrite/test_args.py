# Copyright 2023 Huawei Technologies Co., Ltd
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
"""Tests for rewritten network arguments and generated module lifetimes."""
import gc
import inspect
import linecache
import os
import sys
import weakref

import mindspore.nn as nn
from mindspore.rewrite import SymbolTree, Node, ScopedValue


class SubNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU()

    def construct(self, x):
        x = self.relu(x)
        return x

class MyNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU()
        self.sub_net = SubNet()

    def construct(self, x):
        x = self.relu(x)
        x = self.sub_net(x)
        return x

def test_add_arg_to_subtree():
    """
    Feature: Rewrite add args to subtree.
    Description: Rewrite add args to subtree.
    Expectation: Success.
    """
    net = MyNet()
    stree = SymbolTree.create(net)

    sub_net = stree.get_node("sub_net")
    subtree: SymbolTree = sub_net.get_sub_tree()
    # add input for stree
    new_input = Node.create_input("new_input")
    last_input = subtree.get_inputs()[-1]
    subtree.insert(subtree.after(last_input), new_input)
    # add arg for tree node
    sub_net.get_handler().append_kwarg({"new_input": ScopedValue.create_naming_value("x")})
    # check results
    codes = stree.get_code()
    assert codes.count("def construct(self, x, new_input=None):") == 1
    assert codes.count("x = self.sub_net(x, new_input=x)") == 1


def test_generated_module_lifetime(tmp_path, monkeypatch):
    """
    Feature: Rewrite generated module lifetime.
    Description: Repeatedly export networks and retain their generated classes after releasing the networks.
    Expectation: Source remains available while a class is retained and the module is reclaimed after release.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    for _ in range(3):
        tree = SymbolTree.create(SubNet())
        network = tree.get_network()
        network_cls = type(network)
        module_name = network_cls.__module__
        source_file = inspect.getfile(network_cls)
        class_ref = weakref.ref(network_cls)
        module_ref = weakref.ref(sys.modules[module_name])

        del network, tree
        gc.collect()
        assert getattr(sys.modules[module_name], network_cls.__name__) is network_cls
        assert vars(sys.modules[module_name])[network_cls.__name__] is network_cls
        assert f"class {network_cls.__name__}" in inspect.getsource(network_cls)

        del network_cls
        gc.collect()
        assert module_name not in sys.modules
        assert class_ref() is None
        assert module_ref() is None
        assert source_file not in linecache.cache
        assert os.path.isfile(source_file)

    assert sys.path.count(str(tmp_path / "rewritten_network")) <= 1


def test_generated_module_lives_with_retained_subcell(tmp_path, monkeypatch):
    """
    Feature: Rewrite a generated subcell.
    Description: Keep a generated subcell alive after releasing its parent network.
    Expectation: The subcell supports another rewrite and its module is removed after release.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    network = SymbolTree.create(MyNet()).get_network()
    module_name = type(network).__module__
    subcell = network.sub_net
    assert type(subcell).__module__ == module_name
    network_ref = weakref.ref(network)

    del network
    gc.collect()
    assert network_ref() is None
    assert SymbolTree.create(subcell).get_code()

    del subcell
    gc.collect()
    assert module_name not in sys.modules


def test_generated_modules_from_same_tree_are_independent(tmp_path, monkeypatch):
    """
    Feature: Multiple exports of the same SymbolTree.
    Description: Export two networks from one tree and release them independently.
    Expectation: Releasing one export cleans up its module and preserves source lookup for the other export.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    tree = SymbolTree.create(SubNet())
    first = tree.get_network()
    second = tree.get_network()
    first_name = type(first).__module__
    second_name = type(second).__module__
    assert first_name != second_name

    del second
    gc.collect()
    assert second_name not in sys.modules
    assert f"class {type(first).__name__}" in inspect.getsource(type(first))

    del first
    gc.collect()
    assert first_name not in sys.modules
