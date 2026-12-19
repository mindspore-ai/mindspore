"""Explicit boundary for PyTorch FX node metadata tracing."""

from contextlib import contextmanager


_NOT_IMPLEMENTED_MESSAGE = (
    "MSAdapter does not support PyTorch FX node metadata tracing. "
    "Graph compilation requires a PyTorch FX tracing runtime."
)


@contextmanager
def preserve_node_meta(enable=True):
    """Reject enabled FX metadata capture and preserve PyTorch's disabled no-op."""
    if not enable:
        yield
        return
    raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)


__all__ = ["preserve_node_meta"]
