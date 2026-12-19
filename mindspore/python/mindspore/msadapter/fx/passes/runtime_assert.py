"""Explicit boundary for PyTorch FX deferred runtime assertions."""


_NOT_IMPLEMENTED_MESSAGE = (
    "MSAdapter does not support PyTorch FX deferred runtime assertions. "
    "Graph compilation requires a PyTorch symbolic-shape runtime."
)


def insert_deferred_runtime_asserts(graph_module, shape_env, name, export=False):
    """Reject unsupported runtime-assert graph rewriting explicitly."""
    del graph_module, shape_env, name, export
    raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)


__all__ = ["insert_deferred_runtime_asserts"]
