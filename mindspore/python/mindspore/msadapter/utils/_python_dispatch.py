"""Context-local dispatch modes for supported Adapter operations."""

from msadapter import Tensor
from msadapter._ops import _mode_stack


def is_traceable_wrapper_subclass(t: object):
    """Check whether a Tensor subclass implements the flatten protocol."""
    # Exclude plain Tensor even when it exposes the flatten protocol.
    is_subclass = isinstance(t, Tensor) and type(t) is not Tensor  # pylint: disable=unidiomatic-typecheck
    return (
        is_subclass
        and hasattr(t, "__tensor_flatten__")
        and hasattr(t, "__tensor_unflatten__")
    )


def is_in_torch_dispatch_mode(include_infra_modes=True) -> bool:
    """Report active modes, optionally excluding infrastructure modes."""
    modes = _mode_stack.get()
    return bool(modes) if include_infra_modes else any(not mode.is_infra_mode() for mode in modes)


class TorchDispatchMode:
    """Intercept supported operations in the current execution context."""

    supports_higher_order_operators = False

    def __init__(self, _dispatch_key=None):
        if _dispatch_key is not None:
            self._dispatch_key = _dispatch_key

    @classmethod
    def is_infra_mode(cls) -> bool:
        """User modes are not infrastructure modes by default."""
        return False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        raise NotImplementedError

    def __enter__(self):
        _mode_stack.set(_mode_stack.get() + (self,))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        modes = _mode_stack.get()
        if not modes or modes[-1] is not self:
            raise RuntimeError("TorchDispatchMode contexts must exit in reverse order")
        _mode_stack.set(modes[:-1])
