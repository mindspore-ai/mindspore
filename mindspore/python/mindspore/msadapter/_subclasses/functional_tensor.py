"""Import-parity name for ``torch._subclasses.functional_tensor``; no functionalization."""

from .fake_tensor import _NOT_IMPLEMENTED_MESSAGE


class FunctionalTensor:
    """Placeholder name; nothing here wraps or unwraps functional tensors."""

    # torch lists the metadata operator set here. MSAdapter has no functional tensors, so the
    # set is genuinely empty and code doing ``set(FunctionalTensor.metadata_fns)`` stays valid.
    metadata_fns = frozenset()

    def __new__(cls, *args, **kwargs):
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)


__all__ = ["FunctionalTensor"]
