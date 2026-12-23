"""Editable FX-style graphs and executable graph modules."""

import re
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import msadapter.nn as nn

from .node import Node, map_arg


_VALID_OPS = {"placeholder", "get_attr", "call_function", "call_method", "call_module", "output"}
_UNSET = object()


class CodeGen:
    """Code-generation customization base matching the FX graph interface."""

    def gen_fn_def(self, free_vars: List[str], maybe_return_tuple: bool = False) -> str:
        """Return a function definition for the graph's free variables."""
        del maybe_return_tuple
        return f"def forward(self, {', '.join(free_vars)}):"


class Graph:
    """Mutable, ordered graph with node use-def links and safe rewrite helpers."""

    def __init__(self, owning_module=None, tracer_cls=None):
        self.owning_module = owning_module
        self.tracer_cls = tracer_cls
        self._nodes: List[Node] = []
        self._names = set()
        self._insertion_index: Optional[int] = None
        self._codegen = CodeGen()

    @property
    def nodes(self) -> Tuple[Node, ...]:
        """Return graph nodes in execution order as an immutable snapshot."""
        return tuple(self._nodes)

    def __iter__(self) -> Iterator[Node]:
        return iter(self._nodes)

    def __len__(self) -> int:
        return len(self._nodes)

    def _unique_name(self, name: str) -> str:
        """Return a valid graph-unique identifier based on ``name``."""
        if not isinstance(name, str):
            raise TypeError("Node name must be a string")
        stem = re.sub(r"\W", "_", name)
        if not stem:
            stem = "_unnamed"
        elif stem[0].isdigit():
            stem = f"_{stem}"
        candidate = stem
        suffix = 1
        while candidate in self._names:
            candidate = f"{stem}_{suffix}"
            suffix += 1
        self._names.add(candidate)
        return candidate

    def _rename_node(self, node: Node, name: str) -> str:
        """Reserve a unique replacement name for an existing node."""
        self._check_node(node)
        if not isinstance(name, str):
            raise TypeError("Node name must be a string")
        if name == node.name:
            return name
        self._names.discard(node.name)
        return self._unique_name(name)

    @staticmethod
    def _default_name(op: str, target: Any) -> str:
        """Choose a readable base name for a node target."""
        if op in ("placeholder", "get_attr", "call_module", "call_method"):
            return str(target)
        if op == "output":
            return "output"
        return getattr(target, "__name__", target.__class__.__name__)

    def create_node(
        self,
        op: str,
        target: Any,
        args: Tuple[Any, ...] = (),
        kwargs: Optional[Dict[str, Any]] = None,
        name: Optional[str] = None,
        type_expr: Optional[Any] = None,
    ) -> Node:
        """Create and insert one node at the active graph insertion point."""
        if op not in _VALID_OPS:
            raise ValueError(f"Unsupported node operation {op!r}")
        if not args:
            args = ()
        elif not isinstance(args, tuple):
            raise AssertionError(f"args must be a tuple, got {type(args)}")
        if not kwargs:
            kwargs = {}
        elif not isinstance(kwargs, dict):
            raise AssertionError(f"kwargs must be a dict, got {type(kwargs)}")
        base_name = self._default_name(op, target) if name is None else name
        node_name = self._unique_name(base_name)
        node = Node(self, node_name, op, target, args, kwargs, type_expr)
        if self._insertion_index is None:
            self._nodes.append(node)
        else:
            self._nodes.insert(self._insertion_index, node)
            self._insertion_index += 1
        return node

    def placeholder(self, name: str, type_expr=None, default_value=_UNSET) -> Node:
        """Create a function input node with an optional default value."""
        args = () if default_value is _UNSET else (default_value,)
        return self.create_node("placeholder", name, args=args, type_expr=type_expr)

    def get_attr(self, qualified_name: str, type_expr=None) -> Node:
        """Create a node reading an attribute from the owning module."""
        return self.create_node("get_attr", qualified_name, type_expr=type_expr)

    def call_function(self, target: Callable, args: Tuple[Any, ...], kwargs=None) -> Node:
        """Create a node calling a Python function or operator overload."""
        return self.create_node("call_function", target, args, kwargs or {})

    def call_method(self, method_name: str, args: Tuple[Any, ...], kwargs=None) -> Node:
        """Create a node calling a method on its first positional argument."""
        return self.create_node("call_method", method_name, args, kwargs or {})

    def call_module(self, module_name: str, args: Tuple[Any, ...], kwargs=None) -> Node:
        """Create a node invoking a submodule by qualified name."""
        return self.create_node("call_module", module_name, args, kwargs or {})

    def output(self, result: Any, type_expr=None) -> Node:
        """Create the graph output node."""
        return self.create_node("output", "output", (result,), type_expr=type_expr)

    @contextmanager
    def _insert_at(self, index: int):
        """Set a temporary insertion point and restore any enclosing point."""
        previous = self._insertion_index
        self._insertion_index = index
        try:
            yield
        finally:
            self._insertion_index = previous

    @contextmanager
    def inserting_before(self, node: Node):
        """Insert new nodes immediately before ``node`` in creation order."""
        self._check_node(node)
        with self._insert_at(self._nodes.index(node)):
            yield

    @contextmanager
    def inserting_after(self, node: Node):
        """Insert new nodes immediately after ``node`` in creation order."""
        self._check_node(node)
        with self._insert_at(self._nodes.index(node) + 1):
            yield

    def _check_node(self, node: Node) -> None:
        """Check that a node belongs to this graph and remains live."""
        if not isinstance(node, Node):
            raise TypeError(f"Expected an FX Node, but got {type(node).__name__}")
        if node.graph is not self or node not in self._nodes:
            raise ValueError("Node does not belong to this graph")

    def _move_before(self, anchor: Node, node: Node) -> None:
        """Move one node before another while preserving graph ownership."""
        self._check_node(anchor)
        self._check_node(node)
        if anchor is node:
            return
        self._nodes.remove(node)
        self._nodes.insert(self._nodes.index(anchor), node)

    def _move_after(self, anchor: Node, node: Node) -> None:
        """Move one node after another while preserving graph ownership."""
        self._check_node(anchor)
        self._check_node(node)
        if anchor is node:
            return
        self._nodes.remove(node)
        self._nodes.insert(self._nodes.index(anchor) + 1, node)

    def erase_node(self, node: Node) -> None:
        """Remove an unused node, rejecting removal while users remain."""
        self._check_node(node)
        if node.users:
            user_names = ", ".join(user.name for user in node.users)
            raise RuntimeError(f"Cannot erase node {node.name} because it still has users {user_names}")
        for input_node in node.all_input_nodes:
            input_node.users.pop(node, None)
        self._nodes.remove(node)
        self._names.discard(node.name)

    def node_copy(self, node: Node, arg_transform: Callable[[Node], Any] = lambda x: x) -> Node:
        """Copy one node while transforming its input-node references."""
        if not isinstance(node, Node):
            raise TypeError(f"Expected an FX Node, but got {type(node).__name__}")
        args = map_arg(node.args, arg_transform)
        kwargs = map_arg(node.kwargs, arg_transform)
        if not isinstance(args, tuple):
            raise AssertionError(f"Expected args to be tuple, got {type(args)}")
        if not isinstance(kwargs, dict):
            raise AssertionError(f"Expected kwargs to be dict, got {type(kwargs)}")
        new_node = self.create_node(
            node.op, node.target, args, kwargs, name=node.name, type_expr=node.type
        )
        new_node.meta = dict(node.meta)
        return new_node

    def find_nodes(self, op=None, target=None) -> List[Node]:
        """Find nodes matching an optional operation and target pair."""
        return [
            node for node in self._nodes
            if (op is None or node.op == op) and (target is None or node.target is target or node.target == target)
        ]

    def eliminate_dead_code(self) -> bool:
        """Remove unused pure nodes and return whether the graph changed."""
        changed = False
        while True:
            dead_nodes = [
                node for node in reversed(self._nodes)
                if not node.users and not node.is_impure()
            ]
            if not dead_nodes:
                return changed
            for node in dead_nodes:
                if node in self._nodes and not node.users and not node.is_impure():
                    self.erase_node(node)
                    changed = True

    def lint(self, root=None, verbose=False) -> None:
        """Validate node ownership, topological order, names, and reverse edges."""
        del root, verbose
        positions = {node: index for index, node in enumerate(self._nodes)}
        seen_names = set()
        expected_users = {node: set() for node in self._nodes}
        for node in self._nodes:
            if node.graph is not self:
                raise RuntimeError(f"Node {node.name} belongs to a different graph")
            if node.name in seen_names:
                raise RuntimeError(f"Node redefined name {node.name}!")
            seen_names.add(node.name)
            for input_node in node.all_input_nodes:
                if input_node not in positions:
                    raise RuntimeError(
                        f"Argument {input_node.name!r} of Node {node.name!r} does not belong "
                        "to this Graph, but was used as an argument! If you are copying nodes "
                        "from another graph, make sure to use ``arg_transform`` on node_copy() "
                        f"to remap values\n{self}"
                    )
                if positions[input_node] >= positions[node]:
                    raise RuntimeError(
                        f"Node {node.name} uses {input_node.name} before it is defined"
                    )
                expected_users[input_node].add(node)
        for node, users in expected_users.items():
            if users != set(node.users):
                raise RuntimeError(f"Use-def links are inconsistent for node {node.name}")

    def set_codegen(self, codegen: CodeGen) -> None:
        """Set the graph code-generation customization object."""
        if not isinstance(codegen, CodeGen):
            raise TypeError("codegen must be an FX CodeGen instance")
        self._codegen = codegen

    def __str__(self) -> str:
        """Return the graph as a readable, one-node-per-line representation."""
        return "\n".join(node.format_node() for node in self._nodes)


class GraphModule(nn.Module):
    """Module that executes a mutable FX graph against an Adapter module root."""

    def __init__(self, root, graph: Graph, class_name: str = "GraphModule"):
        if not isinstance(graph, Graph):
            raise TypeError(f"graph must be a Graph, but got {type(graph).__name__}")
        super().__init__()
        self.graph = graph
        if isinstance(root, dict):
            root_module = nn.Module()
            for name, value in root.items():
                setattr(root_module, name, value)
            self._root = root_module
        else:
            self._root = root if root is not None else nn.Module()
        self._graph_module_class_name = class_name
        self._recompile_count = 0
        self.meta = {}
        self.recompile()

    @property
    def code(self) -> str:
        """Return a readable graph listing for diagnostics."""
        return str(self.graph)

    def get_submodule(self, target: str):
        """Resolve a qualified submodule from the wrapped root module."""
        if not target:
            return self._root
        if hasattr(self._root, "get_submodule"):
            return self._root.get_submodule(target)
        current = self._root
        for atom in target.split("."):
            current = getattr(current, atom)
        return current

    def _get_attr(self, target: str):
        """Resolve a qualified root attribute for a get_attr node."""
        current = self._root
        for atom in target.split("."):
            current = getattr(current, atom)
        return current

    def _bind_inputs(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Dict[Node, Any]:
        """Bind call arguments to graph placeholders with defaults and varargs."""
        placeholders = [node for node in self.graph.nodes if node.op == "placeholder"]
        values: Dict[Node, Any] = {}
        positional_index = 0
        consumed_keywords = set()
        for node in placeholders:
            name = str(node.target)
            if name.startswith("**"):
                values[node] = {key: value for key, value in kwargs.items() if key not in consumed_keywords}
                consumed_keywords.update(kwargs)
                continue
            if name.startswith("*"):
                values[node] = args[positional_index:]
                positional_index = len(args)
                continue
            if name in kwargs and positional_index < len(args):
                raise TypeError(f"Multiple values for graph argument: {name}")
            if name in kwargs:
                values[node] = kwargs[name]
                consumed_keywords.add(name)
            elif positional_index < len(args):
                values[node] = args[positional_index]
                positional_index += 1
            elif node.args:
                values[node] = node.args[0]
            else:
                raise TypeError(f"Missing required graph argument: {name}")
        if positional_index < len(args):
            raise TypeError("Too many positional arguments for graph placeholders")
        unexpected = set(kwargs) - consumed_keywords
        if unexpected:
            names = ", ".join(sorted(unexpected))
            raise TypeError(f"Unexpected graph keyword arguments: {names}")
        return values

    def forward(self, *args, **kwargs):
        """Execute graph nodes in order and return the output node's value."""
        environment = self._bind_inputs(args, kwargs)
        for node in self.graph.nodes:
            if node.op == "placeholder":
                continue
            if node.op == "get_attr":
                environment[node] = self._get_attr(node.target)
                continue
            node_args = map_arg(node.args, lambda input_node: environment[input_node])
            node_kwargs = map_arg(node.kwargs, lambda input_node: environment[input_node])
            if node.op == "call_function":
                environment[node] = node.target(*node_args, **node_kwargs)
            elif node.op == "call_method":
                environment[node] = getattr(node_args[0], node.target)(*node_args[1:], **node_kwargs)
            elif node.op == "call_module":
                environment[node] = self.get_submodule(node.target)(*node_args, **node_kwargs)
            elif node.op == "output":
                return node_args[0]
            else:
                raise RuntimeError(f"Unsupported graph operation {node.op!r}")
        raise RuntimeError("Graph has no output node")

    def recompile(self) -> None:
        """Validate graph structure before subsequent execution."""
        self.graph.lint(self._root)
        self._recompile_count += 1


__all__ = ["CodeGen", "Graph", "GraphModule"]
