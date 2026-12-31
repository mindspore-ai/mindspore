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
    """Operator overload bound to a qualified name and an optional Python callable."""

    def __init__(self, qualified_name=None, op=None):
        self._qualified_name = qualified_name
        self._op = op
        name = qualified_name or ""
        if "::" in name:
            self.__name__ = name.split("::", 1)[1]
        else:
            parts = name.split(".")
            self.__name__ = ".".join(parts[1:]) if len(parts) > 1 else name

    def __call__(self, *args, **kwargs):
        if self._op is not None:
            return self._op(*args, **kwargs)
        raise NotImplementedError(f"OpOverload {self._qualified_name} is not implemented")

    def __repr__(self):
        return f"OpOverload({self._qualified_name})"


class OpOverloadPacket:
    """Base type for operator packets such as ``torch.ops.prim.device``."""


__all__ = ['OpOverload', 'OpOverloadPacket']
