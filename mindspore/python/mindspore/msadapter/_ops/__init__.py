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
    """Base type for operator packets such as ``torch.ops.prim.device``."""


__all__ = ['OpOverload', 'OpOverloadPacket']
