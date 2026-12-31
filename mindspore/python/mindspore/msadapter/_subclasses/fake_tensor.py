"""Import-parity names for ``torch._subclasses.fake_tensor``; no fake execution happens here.

MindSpore has no fake-tensor subsystem, so ``FakeTensor`` and ``FakeTensorMode`` can only
exist as unconstructible names: imports succeed and ``isinstance`` checks are meaningful,
while anything that truly needs shape-only execution fails loudly instead of running real
kernels under a fake-mode promise.
"""

from contextlib import contextmanager


_NOT_IMPLEMENTED_MESSAGE = (
    "MSAdapter has no fake-tensor subsystem: FakeTensor/FakeTensorMode exist only for "
    "torch._subclasses import parity. Code that needs fake execution must run on PyTorch."
)


class FakeTensor:
    """Placeholder name; deliberately not a Tensor subclass, so construction cannot allocate."""

    def __new__(cls, *args, **kwargs):
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)


class FakeTensorMode:
    """Placeholder name; construction is refused so no real kernel runs under a fake promise."""

    def __new__(cls, *args, **kwargs):
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)


def is_fake(x: object) -> bool:
    """Return whether ``x`` is a fake tensor: always False, because none can exist here."""
    return isinstance(x, FakeTensor)


@contextmanager
def unset_fake_temporarily():
    """Disable the active fake-tensor mode for the lifetime of the context.

    MSAdapter has no fake-tensor mode, so there is nothing to suspend. Yield
    ``None`` like PyTorch does when no fake mode is active and restore no state.
    """
    yield None


__all__ = ["FakeTensor", "FakeTensorMode", "is_fake", "unset_fake_temporarily"]
