"""Graph compilation utilities compatible with ``torch._functorch``."""

import operator


def raise_getitems(graph_module):
    """Move getitem nodes next to their parent, matching PyTorch FX ordering.

    Args:
        graph_module: A graph module with ``graph.find_nodes``, node
            ``all_input_nodes`` and ``append`` methods, and ``recompile``.

    Returns:
        The same graph module after recompilation.

    Raises:
        AssertionError: If a getitem node does not have exactly one graph input.
    """
    graph = graph_module.graph
    getitem_nodes = list(graph.find_nodes(op="call_function", target=operator.getitem))
    for node in reversed(getitem_nodes):
        if len(node.all_input_nodes) != 1:
            raise AssertionError(
                f"expected node {node.name} to have 1 input node, got {len(node.all_input_nodes)}"
            )
        node.all_input_nodes[0].append(node)
    graph_module.recompile()
    return graph_module


__all__ = ["raise_getitems"]
