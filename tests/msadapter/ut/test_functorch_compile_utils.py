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
"""Tests for functorch graph utilities used by the compiler passes."""

import operator
import sys

import pytest

from mindspore import msadapter
from msadapter._functorch.compile_utils import raise_getitems


class FakeNode:
    """Small graph node implementing the FX ordering protocol."""

    def __init__(self, name, op, target, inputs=()):
        self.name = name
        self.op = op
        self.target = target
        self.all_input_nodes = list(inputs)
        self.order = []
        self.graph = None

    def append(self, node):
        """Record the same append operation used by FX Node."""
        self.order.append(node)
        self.graph.nodes.remove(node)
        self.graph.nodes.insert(self.graph.nodes.index(self) + 1, node)


class FakeGraph:
    """Graph fixture exposing the subset used by raise_getitems."""

    def __init__(self, nodes):
        self.nodes = nodes
        for node in nodes:
            node.graph = self

    def find_nodes(self, op, target):
        return [node for node in self.nodes if node.op == op and node.target is target]


class FakeGraphModule:
    """Graph module that records recompilation requests."""

    def __init__(self, graph):
        self.graph = graph
        self.recompile_count = 0

    def recompile(self):
        self.recompile_count += 1


@pytest.mark.parametrize("nodes", [[], [FakeNode("value", "call_function", object())]])
def test_raise_getitems_recompiles_empty_and_non_getitem_graphs(nodes):
    """Recompile once even when no getitem nodes are present."""
    graph_module = FakeGraphModule(FakeGraph(nodes))
    assert raise_getitems(graph_module) is graph_module
    assert graph_module.recompile_count == 1


def test_raise_getitems_moves_nodes_in_reverse_order():
    """Preserve sibling order while moving projections beside their parent."""
    parent = FakeNode("parent", "call_function", object())
    first = FakeNode("first", "call_function", operator.getitem, [parent])
    second = FakeNode("second", "call_function", operator.getitem, [parent])
    graph_module = FakeGraphModule(FakeGraph([parent, first, second]))
    assert raise_getitems(graph_module) is graph_module
    assert parent.order == [second, first]
    assert graph_module.graph.nodes == [parent, first, second]
    assert graph_module.recompile_count == 1


def test_raise_getitems_is_stable_when_repeated():
    """Keep graph ordering stable across repeated transformation calls."""
    parent = FakeNode("parent", "call_function", object())
    first = FakeNode("first", "call_function", operator.getitem, [parent])
    second = FakeNode("second", "call_function", operator.getitem, [parent])
    graph_module = FakeGraphModule(FakeGraph([parent, first, second]))

    raise_getitems(graph_module)
    first_result = list(graph_module.graph.nodes)
    raise_getitems(graph_module)

    assert graph_module.graph.nodes == first_result
    assert graph_module.recompile_count == 2


@pytest.mark.parametrize("inputs", [[], [object(), object()]])
def test_raise_getitems_rejects_malformed_input_counts(inputs):
    """Reject malformed getitem nodes before recompiling the graph."""
    node = FakeNode("invalid", "call_function", operator.getitem, inputs)
    graph_module = FakeGraphModule(FakeGraph([node]))
    with pytest.raises(AssertionError, match="expected node invalid to have 1 input node"):
        raise_getitems(graph_module)
    assert graph_module.recompile_count == 0


def test_functorch_compatibility_import_through_torch_proxy():
    """Resolve the utility through the redirected PyTorch package path."""
    assert sys.modules["msadapter"] is msadapter
    import torch._functorch.compile_utils as compile_utils

    assert compile_utils.raise_getitems is raise_getitems


def test_raise_getitems_with_adapter_fx_graph():
    """Move real FX getitem nodes next to their parent and keep execution valid."""
    from msadapter import fx

    def pair(value):
        return value, -value

    graph = fx.Graph()
    value = graph.placeholder("value")
    parent = graph.call_function(pair, (value,))
    extra = graph.call_function(operator.neg, (value,))
    first = graph.call_function(operator.getitem, (parent, 0))
    second = graph.call_function(operator.getitem, (parent, 1))
    output = graph.output((first, second))
    module = fx.GraphModule({}, graph)

    assert raise_getitems(module) is module
    assert list(module.graph.nodes) == [value, parent, first, second, extra, output]
    assert module(3) == (3, -3)
