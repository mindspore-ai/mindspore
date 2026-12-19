"""Import-compatible tracing guard boundary for optional FX compilation.

MindSpore does not provide PyTorch's fake-tensor tracing runtime.  The
AttnRes eager path only needs the guard names to be importable and to report
that no trace is active.  Constructing or entering a real tracing context
therefore fails explicitly instead of claiming that graph tracing is
supported.
"""

import threading
from contextlib import contextmanager


_TRACING_CONTEXT = threading.local()
_NOT_IMPLEMENTED_MESSAGE = (
    "MSAdapter does not support PyTorch fake-tensor tracing contexts. "
    "Graph compilation requires a PyTorch tracing runtime."
)


class TracingContext:
    """PyTorch guard context name with an explicit unsupported boundary."""

    def __init__(self, fake_mode):
        del fake_mode
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)

    @staticmethod
    def try_get():
        """Return the active context, or ``None`` outside a trace."""
        return getattr(_TRACING_CONTEXT, "current", None)

    @staticmethod
    def get():
        """Return the active context and match PyTorch's outside-trace error."""
        context = TracingContext.try_get()
        if context is None:
            raise RuntimeError("TracingContext.get() must be called within an ongoing trace.")
        return context


@contextmanager
def tracing(context):
    """Install a supplied context for compatibility-only guard queries.

    A non-``None`` context is rejected because MSAdapter cannot execute the
    fake-tensor tracing runtime that owns such a context.
    """
    if context is not None:
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)
    previous = getattr(_TRACING_CONTEXT, "current", None)
    _TRACING_CONTEXT.current = context
    try:
        yield context
    finally:
        _TRACING_CONTEXT.current = previous


def active_fake_mode():
    """Return no fake mode when MSAdapter is outside a tracing context."""
    context = TracingContext.try_get()
    return getattr(context, "fake_mode", None) if context is not None else None


def detect_fake_mode(args):
    """Return no fake mode for MSAdapter values.

    Args:
        args: Values that a PyTorch implementation would inspect.
    """
    del args
    return None


__all__ = ["TracingContext", "active_fake_mode", "detect_fake_mode", "tracing"]
