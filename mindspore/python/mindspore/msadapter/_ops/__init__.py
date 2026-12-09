"""Operator overload types exposed as ``torch._ops`` by the MSAdapter frontend."""

class OpOverload:
    """Operator overload bound to a qualified name and an optional Python callable."""

    def __init__(self, qualified_name=None, op=None):
        self._qualified_name = qualified_name
        self._op = op

    def __call__(self, *args, **kwargs):
        if self._op is not None:
            return self._op(*args, **kwargs)
        raise NotImplementedError(f"OpOverload {self._qualified_name} is not implemented")

    def __repr__(self):
        return f"OpOverload({self._qualified_name})"


class OpOverloadPacket:
    """Placeholder for ``torch._ops.OpOverloadPacket``.

    HyperParallel only binds this name at module scope and passes the class object to
    ``isinstance``; no packet is ever constructed on the supported paths, so nothing is
    implemented here. Overload resolution is tracked separately.
    """


__all__ = ['OpOverload', 'OpOverloadPacket']
