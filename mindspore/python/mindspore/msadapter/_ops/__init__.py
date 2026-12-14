"""Operator overload types exposed as ``torch._ops`` by the MSAdapter frontend."""
from contextvars import ContextVar


_mode_stack = ContextVar("msadapter_dispatch_modes", default=())


def _dispatch_mode(op, args, kwargs):
    """Redispatch inside a callback to the next outer mode, not to itself."""
    modes = _mode_stack.get()
    if not modes:
        return OpOverload.__call__(op, *args, **kwargs)
    token = _mode_stack.set(modes[:-1])
    try:
        source = args[0] if args else kwargs["input"]
        result = modes[-1].__torch_dispatch__(op, (type(source),), args, kwargs)
        if result is NotImplemented:
            raise TypeError(f"{op} is not implemented by {type(modes[-1]).__name__}")
        return result
    finally:
        _mode_stack.reset(token)


class OpOverload:
    """Bind a direct Python call and, for registered native ops, a dispatch handler."""

    def __init__(self, qualified_name=None, op=None, *, dispatch=None):
        self._qualified_name = qualified_name
        self._op = op
        self.dispatch = dispatch

    def name(self):
        """Return the qualified operator name, including its namespace."""
        return self._qualified_name

    def __call__(self, *args, **kwargs):
        if self._op is not None:
            return self._op(*args, **kwargs)
        raise NotImplementedError(f"OpOverload {self._qualified_name} is not implemented")

    def __repr__(self):
        return f"OpOverload({self._qualified_name})"


class OpOverloadPacket:
    """Forward calls to the default overload bound by the instance or subclass."""

    default = None

    def __init__(self, default=None):
        if default is not None:
            self.default = default

    def __call__(self, *args, **kwargs):
        if self.default is None:
            raise TypeError("OpOverloadPacket has no default overload")
        return self.default(*args, **kwargs)


__all__ = ['OpOverload', 'OpOverloadPacket']
