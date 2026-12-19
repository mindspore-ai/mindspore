"""PyTorch-compatible graph editing interfaces used by Adapter compilers."""

from .graph import CodeGen, Graph, GraphModule
from .node import Node, has_side_effect, map_aggregate, map_arg
from . import _pytree


class Proxy:
    """Lightweight symbolic value associated with one graph node."""

    def __init__(self, node, tracer=None):
        self.node = node
        self.tracer = tracer

    def __repr__(self):
        return f"Proxy({self.node!r})"


def wrap(function):
    """Return a callable unchanged for compatibility with ``torch.fx.wrap``."""
    return function


__all__ = [
    "CodeGen",
    "Graph",
    "GraphModule",
    "Node",
    "Proxy",
    "_pytree",
    "has_side_effect",
    "map_aggregate",
    "map_arg",
    "wrap",
]
