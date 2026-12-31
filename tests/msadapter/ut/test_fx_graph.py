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
"""Tests for FX graph nodes, graph rewriting, and graph module execution."""

import gc
import operator
import weakref
from types import SimpleNamespace

import pytest

from mindspore import msadapter  # pylint: disable=unused-import
from msadapter import fx, library, ops


def test_eliminate_dead_code_preserves_registered_inplace_operator():
    """Preserve an unused side-effectful op looked up again after marking it."""
    definition = library.Library("fx_dce_fixture", "FRAGMENT")
    definition.define("copy_(Tensor(a!) target, Tensor source) -> ()")
    fx.node.has_side_effect(ops.fx_dce_fixture.copy_.default)
    graph = fx.Graph()
    target = graph.placeholder("target")
    source = graph.placeholder("source")
    inplace = graph.call_function(ops.fx_dce_fixture.copy_.default, (target, source))
    unused = graph.call_function(operator.neg, (source,))
    graph.output(target)

    assert graph.eliminate_dead_code()
    assert inplace in graph.nodes
    assert unused not in graph.nodes


def _binary_graph(target=operator.add):
    """Create a small executable graph with two inputs and a binary operation."""
    graph = fx.Graph()
    left = graph.placeholder("left")
    right = graph.placeholder("right")
    result = graph.call_function(target, (left, right))
    graph.output(result)
    return graph, left, right, result


def test_fx_namespace_exposes_node_graph_and_graph_module_through_torch_proxy():
    """Resolve the public FX classes through the redirected Torch package."""
    import torch.fx as torch_fx

    assert torch_fx.Node is fx.Node
    assert torch_fx.Graph is fx.Graph
    assert torch_fx.GraphModule is fx.GraphModule


def test_node_tracks_unique_inputs_users_and_nested_arguments():
    """Keep use-def relationships consistent for nested and repeated inputs."""
    graph = fx.Graph()
    value = graph.placeholder("value")
    other = graph.placeholder("other")
    result = graph.call_function(
        operator.add,
        (value, {"left": [other, value]}),
        {"scale": other},
    )

    assert result.all_input_nodes == [value, other]
    assert set(value.users) == {result}
    assert set(other.users) == {result}
    graph.output(result)
    graph.lint()


def test_graph_assigns_fx_compatible_names_for_duplicates_and_empty_names():
    """Use the native FX suffix and unnamed-node conventions."""
    graph = fx.Graph()
    first = graph.placeholder("value")
    duplicate = graph.placeholder("value")
    unnamed = graph.create_node("call_function", operator.neg, (first,), name="")

    assert first.name == "value"
    assert duplicate.name == "value_1"
    assert unnamed.name == "_unnamed"


def test_replace_all_uses_updates_args_kwargs_and_optional_metadata():
    """Redirect all consumers while preserving metadata when requested."""
    graph = fx.Graph()
    source = graph.placeholder("source")
    replacement = graph.placeholder("replacement")
    result = graph.call_function(operator.add, (source,), {"other": source})
    output = graph.output(result)
    source.meta["origin"] = "input"

    users = source.replace_all_uses_with(replacement, propagate_meta=True)

    assert users == [result]
    assert result.args == (replacement,)
    assert result.kwargs == {"other": replacement}
    assert replacement.meta["origin"] == "input"
    assert source.users == {}
    graph.lint()
    assert output.args == (result,)


def test_node_replace_input_reports_missing_and_foreign_nodes_at_lint():
    """Match FX by allowing edits and detecting cross-graph references in lint."""
    graph, left, right, result = _binary_graph()
    other_graph = fx.Graph()
    foreign = other_graph.placeholder("foreign")

    with pytest.raises(RuntimeError, match="is not an input"):
        result.replace_input_with(fx.Node(graph, "unattached", "placeholder", "x", (), {}), right)
    result.replace_input_with(left, foreign)
    with pytest.raises(RuntimeError, match="does not belong to this Graph"):
        graph.lint()


def test_graph_insertion_contexts_and_node_append_preserve_order():
    """Insert nodes before or after anchors and move existing nodes safely."""
    graph = fx.Graph()
    value = graph.placeholder("value")
    first = graph.call_function(operator.neg, (value,))
    second = graph.call_function(operator.pos, (first,))
    output = graph.output(second)

    with graph.inserting_before(first):
        before = graph.call_function(operator.abs, (value,))
    with graph.inserting_after(first):
        after = graph.call_function(operator.invert, (value,))

    assert list(graph.nodes) == [value, before, first, after, second, output]
    value.append(after)
    assert list(graph.nodes) == [value, after, before, first, second, output]
    graph.lint()


def test_erase_node_requires_no_users_and_cleans_reverse_edges():
    """Require consumers to be rewritten before deleting their producer."""
    graph = fx.Graph()
    value = graph.placeholder("value")
    result = graph.call_function(operator.neg, (value,))
    graph.output(result)

    with pytest.raises(RuntimeError, match="still has users"):
        graph.erase_node(value)
    output = graph.nodes[-1]
    output.replace_input_with(result, value)
    graph.erase_node(result)
    assert result not in value.users
    graph.lint()


def test_node_copy_transforms_nested_inputs():
    """Copy a graph node while rewriting nested argument references."""
    source_graph = fx.Graph()
    source = source_graph.placeholder("source")
    result = source_graph.call_function(operator.add, ([source],), {"rhs": source})
    result.meta["source"] = "original"
    result.stack_trace = "test frame"
    target_graph = fx.Graph()
    replacement = target_graph.placeholder("replacement")

    copied = target_graph.node_copy(result, lambda node: replacement)

    assert copied.op == "call_function"
    assert copied.target is operator.add
    assert copied.name == result.name
    assert copied.args == ([replacement],)
    assert copied.kwargs == {"rhs": replacement}
    assert copied.meta == {"source": "original"}
    assert copied.meta is not result.meta
    assert copied.stack_trace is None
    target_graph.output(copied)
    target_graph.lint()


def test_graph_module_executes_nested_outputs_and_recompiles_after_rewrite():
    """Execute graph operations over nested arguments and refreshed graph state."""
    graph, left, _, result = _binary_graph(operator.mul)
    graph.nodes[-1].args = ((result, {"left": left}),)
    module = fx.GraphModule({}, graph)

    assert module(3, 4) == (12, {"left": 3})
    assert module.recompile() is None
    assert module(2, 5) == (10, {"left": 2})


def test_graph_module_resolves_root_attributes_and_module_methods():
    """Execute get_attr and call_method nodes using a supplied root object."""
    root = SimpleNamespace(scale=3)
    graph = fx.Graph()
    value = graph.placeholder("value")
    scale = graph.get_attr("scale")
    product = graph.call_function(operator.mul, (value, scale))
    string = graph.call_method("__str__", (product,))
    graph.output(string)
    module = fx.GraphModule(root, graph)

    assert module(7) == "21"


def test_graph_lint_reports_non_topological_references():
    """Detect nodes moved before their required inputs."""
    graph, left, _, result = _binary_graph()
    left.append(result)
    with pytest.raises(RuntimeError, match="before it is defined"):
        graph.lint()


def test_graph_lints_cross_graph_inputs_and_keeps_renamed_nodes_unique():
    """Detect foreign inputs and normalize requested names to unique names."""
    graph, left, right, _ = _binary_graph()
    foreign_graph = fx.Graph()
    foreign = foreign_graph.placeholder("foreign")

    foreign_use = graph.call_function(operator.add, (foreign, left))
    with pytest.raises(RuntimeError, match="does not belong to this Graph"):
        graph.lint()
    graph.erase_node(foreign_use)
    left.name = right.name
    assert left.name == "right_1"
    graph.lint()

    broken_graph, broken_left, broken_right, _ = _binary_graph()
    broken_left._name = broken_right.name  # pylint: disable=protected-access
    with pytest.raises(RuntimeError, match="Node redefined name"):
        broken_graph.lint()


def test_dead_code_elimination_preserves_registered_side_effects():
    """Remove dead pure nodes while preserving explicitly impure functions."""

    def record_side_effect(value):
        return value

    fx.has_side_effect(record_side_effect)
    graph = fx.Graph()
    value = graph.placeholder("value")
    dead_pure = graph.call_function(operator.neg, (value,))
    side_effect = graph.call_function(record_side_effect, (value,))
    graph.output(value)

    assert graph.eliminate_dead_code()
    assert dead_pure not in graph.nodes
    assert side_effect in graph.nodes
    graph.lint()


def test_side_effect_registry_releases_graph_closures():
    """Only live graphs should retain registered local functions and their captures."""
    registry = fx.node._side_effectful_functions  # pylint: disable=protected-access

    class Payload:
        pass

    def make_callback():
        payload = Payload()

        def record():
            return payload

        return record

    def build_graph():
        graph = fx.Graph()
        callback = make_callback()
        assert fx.has_side_effect(callback) is callback
        graph.call_function(callback, ())
        graph.call_function(make_callback(), ())
        graph.output(None)
        return graph, weakref.ref(callback), weakref.ref(callback())

    gc.collect()
    initial_size = len(registry)
    graphs = [build_graph() for _ in range(8)]
    gc.collect()
    references = []
    for graph, callback_ref, payload_ref in graphs:
        assert graph.eliminate_dead_code()
        assert len(graph.nodes) == 2
        assert graph.nodes[0].target is callback_ref()
        assert graph.nodes[0].is_impure()
        assert payload_ref() is not None
        graph.lint()
        references.append((weakref.ref(graph), callback_ref, payload_ref))

    del graphs, graph
    gc.collect()
    assert all(graph_ref() is None for graph_ref, _, _ in references)
    assert all(callback_ref() is None for _, callback_ref, _ in references)
    assert all(payload_ref() is None for _, _, payload_ref in references)
    assert len(registry) == initial_size


def test_side_effect_registry_matches_callable_identity():
    """Equal callables need independent registrations, including direct pipeline additions."""
    class Callback:
        def __call__(self):
            return None

        def __eq__(self, other):
            return isinstance(other, Callback)

        def __hash__(self):
            return 0

    registry = fx.node._side_effectful_functions  # pylint: disable=protected-access
    graph = fx.Graph()
    marked = graph.call_function(Callback(), ())
    pure = graph.call_function(Callback(), ())
    mutable = graph.call_function(Callback(), ())
    mutable.target._schema = SimpleNamespace(is_mutable=True)  # pylint: disable=protected-access
    graph.output(None)

    registry.add(marked.target)
    size = len(registry)
    assert fx.has_side_effect(marked.target) is marked.target
    assert len(registry) == size
    assert graph.eliminate_dead_code()
    assert pure not in graph.nodes
    assert marked in graph.nodes
    assert mutable in graph.nodes
    graph.lint()


def test_side_effect_registry_supports_non_weakref_callables():
    """Keep non-weakrefable targets registered until explicitly discarded."""
    class Callback:
        __slots__ = ()

        def __call__(self):
            return None

    registry = fx.node._side_effectful_functions  # pylint: disable=protected-access
    graph = fx.Graph()
    node = graph.call_function(fx.has_side_effect(Callback()), ())
    graph.output(None)
    try:
        assert not graph.eliminate_dead_code()
        assert node in graph.nodes
    finally:
        registry.discard(node.target)
    registry.discard(node.target)
    assert graph.eliminate_dead_code()
    assert node not in graph.nodes
    graph.lint()


@pytest.mark.parametrize(
    "args,kwargs,match",
    [
        ((), {}, "Missing required graph argument"),
        ((1, 2, 3), {}, "Too many positional"),
        ((1, 2), {"unknown": 3}, "Unexpected graph keyword"),
        ((1,), {"left": 2}, "Multiple values"),
    ],
)
def test_graph_module_argument_binding_errors(args, kwargs, match):
    """Report missing, extra, and duplicate call arguments consistently."""
    graph, _, _, _ = _binary_graph()
    module = fx.GraphModule({}, graph)
    with pytest.raises(TypeError, match=match):
        module(*args, **kwargs)


def test_replace_all_uses_with_filters_users_and_validates_metadata():
    """Honor delete_user_cb as a predicate and reject metadata overwrite conflicts."""
    graph = fx.Graph()
    source = graph.placeholder("source")
    replacement = graph.placeholder("replacement")
    kept = graph.call_function(operator.neg, (source,))
    skipped = graph.call_function(operator.abs, (source,))
    graph.output((kept, skipped))
    source.meta["origin"] = "input"

    replaced = source.replace_all_uses_with(
        replacement, delete_user_cb=lambda user: user is kept, propagate_meta=True
    )

    assert replaced == [kept]
    assert kept.args == (replacement,)
    assert skipped.args == (source,)
    assert replacement.meta == {"origin": "input"}
    with pytest.raises(AssertionError, match="already has .meta"):
        source.replace_all_uses_with(replacement, propagate_meta=True)


def test_graph_module_meta_and_node_copy_default_transform():
    """Expose GraphModule metadata and match FX's default node_copy transform."""
    graph, _, _, result = _binary_graph()
    module = fx.GraphModule({}, graph)
    assert module.meta == {}

    target_graph = fx.Graph()
    copied = target_graph.node_copy(result)
    assert copied.op == result.op
    assert copied.args == result.args
    assert copied.kwargs == result.kwargs
