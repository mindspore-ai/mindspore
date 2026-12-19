"""Explicit boundary for PyTorch stateless module parameter rebinding."""

from contextlib import contextmanager


_NOT_IMPLEMENTED_MESSAGE = (
    "MSAdapter does not support PyTorch stateless module rebinding. "
    "Graph compilation requires a PyTorch tracing runtime."
)


@contextmanager
def _reparametrize_module(
    module,
    parameters_and_buffers,
    tie_weights=False,
    strict=False,
    stack_weights=False,
):
    """Reject unsupported trace-time parameter rebinding explicitly."""
    del module, parameters_and_buffers, tie_weights, strict, stack_weights
    raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)
    yield


__all__ = ["_reparametrize_module"]
