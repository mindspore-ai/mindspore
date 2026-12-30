"""FX node data structures and aggregate argument mapping helpers."""

from collections import OrderedDict
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from weakref import WeakValueDictionary

# Node methods intentionally manage Graph-owned node ordering and naming.
# pylint: disable=protected-access


class _SideEffectRegistry:
    """Track targets by identity without keeping graph-local functions alive."""

    def __init__(self):
        self._weak = WeakValueDictionary()
        self._strong = {}

    def add(self, target):
        """Register a target, retaining only those that cannot be weakly referenced."""
        try:
            self._weak[id(target)] = target
        except TypeError:
            self._strong[id(target)] = target

    def discard(self, target):
        """Remove an explicit registration, including a strong fallback."""
        self._weak.pop(id(target), None)
        self._strong.pop(id(target), None)

    def __contains__(self, target):
        key = id(target)
        return key in self._weak or key in self._strong

    def __iter__(self):
        yield from self._weak.values()
        yield from self._strong.values()

    def __len__(self):
        return len(self._weak) + len(self._strong)


_side_effectful_functions = _SideEffectRegistry()
Target = Any


def map_aggregate(value: Any, fn: Callable[[Any], Any]) -> Any:
    """Apply ``fn`` to values in nested tuples, lists, and dictionaries."""
    if isinstance(value, tuple):
        mapped = (map_aggregate(item, fn) for item in value)
        if hasattr(value, "_fields"):
            return type(value)(*mapped)
        return type(value)(mapped)
    if isinstance(value, list):
        return [map_aggregate(item, fn) for item in value]
    if isinstance(value, dict):
        return type(value)((key, map_aggregate(item, fn)) for key, item in value.items())
    return fn(value)


def map_arg(value: Any, fn: Callable[["Node"], Any]) -> Any:
    """Apply ``fn`` to FX nodes contained in a nested argument structure."""
    return map_aggregate(value, lambda item: fn(item) if isinstance(item, Node) else item)


def has_side_effect(function: Callable) -> Callable:
    """Mark a callable as impure so graph dead-code elimination preserves it."""
    _side_effectful_functions.add(function)
    return function


class Node:
    """A graph operation and the producer-consumer edges around that operation."""

    def __init__(
        self,
        graph,
        name: str,
        op: str,
        target: Target,
        args: Tuple[Any, ...],
        kwargs: Dict[str, Any],
        type_expr: Optional[Any] = None,
    ):
        if op not in ("placeholder", "get_attr", "call_function", "call_method", "call_module", "output"):
            raise ValueError(f"Unsupported node operation {op!r}")
        self.graph = graph
        self._name = name
        self.op = op
        self.target = target
        self._args = tuple(args)
        self._kwargs = dict(kwargs)
        self.type = type_expr
        self.meta: Dict[str, Any] = {}
        self.stack_trace: Optional[str] = None
        self.users: Dict[Node, None] = OrderedDict()
        self._update_input_users((), self._all_input_nodes())

    @property
    def name(self) -> str:
        """Return the graph-unique node name."""
        return self._name

    @name.setter
    def name(self, value: str) -> None:
        if not isinstance(value, str):
            raise TypeError("Node name must be a string")
        self._name = self.graph._rename_node(self, value)

    @property
    def args(self) -> Tuple[Any, ...]:
        """Return positional node arguments."""
        return self._args

    @args.setter
    def args(self, value: Tuple[Any, ...]) -> None:
        old_inputs = self._all_input_nodes()
        self._args = tuple(value)
        self._update_input_users(old_inputs, self._all_input_nodes())

    @property
    def kwargs(self) -> Dict[str, Any]:
        """Return keyword node arguments."""
        return self._kwargs

    @kwargs.setter
    def kwargs(self, value: Dict[str, Any]) -> None:
        old_inputs = self._all_input_nodes()
        self._kwargs = dict(value)
        self._update_input_users(old_inputs, self._all_input_nodes())

    @property
    def all_input_nodes(self) -> List["Node"]:
        """Return unique input nodes in first-encounter order."""
        return list(self._all_input_nodes())

    @property
    def prev(self) -> Optional["Node"]:
        """Return the previous node in graph order, if any."""
        index = self.graph._nodes.index(self)
        return self.graph._nodes[index - 1] if index else None

    @property
    def next(self) -> Optional["Node"]:
        """Return the next node in graph order, if any."""
        index = self.graph._nodes.index(self)
        next_index = index + 1
        return self.graph._nodes[next_index] if next_index < len(self.graph._nodes) else None

    def _all_input_nodes(self):
        """Build an insertion-ordered set of nodes referenced by this node."""
        return self._all_input_nodes_for(self._args, self._kwargs)

    @staticmethod
    def _all_input_nodes_for(args, kwargs):
        """Collect input nodes from a proposed argument structure."""
        input_nodes = OrderedDict()
        map_arg((args, kwargs), lambda node: input_nodes.setdefault(node, None))
        return input_nodes

    def _update_input_users(self, old_inputs: Iterable["Node"], new_inputs: Iterable["Node"]) -> None:
        """Update reverse edges after changing positional or keyword arguments."""
        old_nodes = list(old_inputs)
        new_nodes = list(new_inputs)
        new_set = set(new_nodes)
        for node in old_nodes:
            if node not in new_set:
                node.users.pop(self, None)
        for node in new_nodes:
            node.users[self] = None

    def update_arg(self, index: int, value: Any) -> None:
        """Replace one positional argument and refresh the use-def links."""
        args = list(self.args)
        args[index] = value
        self.args = tuple(args)

    def update_kwarg(self, key: str, value: Any) -> None:
        """Replace one keyword argument and refresh the use-def links."""
        kwargs = dict(self.kwargs)
        kwargs[key] = value
        self.kwargs = kwargs

    def replace_input_with(self, old_input: "Node", new_input: "Node") -> None:
        """Replace every occurrence of one input node with another node."""
        if old_input not in self.all_input_nodes:
            raise RuntimeError(f"Node {old_input.name} is not an input to node {self.name}")
        self.args = map_arg(self.args, lambda node: new_input if node is old_input else node)
        self.kwargs = map_arg(self.kwargs, lambda node: new_input if node is old_input else node)

    def replace_all_uses_with(
        self,
        replace_with: "Node",
        delete_user_cb: Optional[Callable[["Node"], bool]] = None,
        *,
        propagate_meta: bool = False,
    ) -> List["Node"]:
        """Redirect consumers to ``replace_with`` and return the changed consumers."""
        if replace_with is self:
            raise ValueError("Cannot replace a node with itself")
        if replace_with.graph is not self.graph:
            raise ValueError("Replacement node belongs to a different graph")
        if propagate_meta:
            if replace_with.meta:
                raise AssertionError(
                    "Called node.replace_all_uses_with(replace_with, propagate_meta=True), "
                    "but replace_with already has .meta keys"
                )
            replace_with.meta.update(self.meta)
        replaced = []
        for user in list(self.users):
            if delete_user_cb is not None and not delete_user_cb(user):
                continue
            user.replace_input_with(self, replace_with)
            replaced.append(user)
        return replaced

    def append(self, node: "Node") -> None:
        """Move ``node`` immediately after this node in the owning graph."""
        self.graph._move_after(self, node)

    def prepend(self, node: "Node") -> None:
        """Move ``node`` immediately before this node in the owning graph."""
        self.graph._move_before(self, node)

    def is_impure(self) -> bool:
        """Return whether dead-code elimination must preserve this node."""
        if self.op in ("placeholder", "call_module", "call_method", "output"):
            return True
        if self.op == "call_function":
            schema = getattr(self.target, "_schema", None)
            return self.target in _side_effectful_functions or bool(
                schema is not None and getattr(schema, "is_mutable", False)
            )
        return False

    def format_node(self) -> str:
        """Return a concise graph representation useful in diagnostics."""
        return f"%{self.name} = {self.op}[{self.target!r}]({self.args!r}, {self.kwargs!r})"

    def __repr__(self) -> str:
        return f"%{self.name}"

    def __str__(self) -> str:
        return self.format_node()


__all__ = ["Node", "Target", "has_side_effect", "map_aggregate", "map_arg"]
