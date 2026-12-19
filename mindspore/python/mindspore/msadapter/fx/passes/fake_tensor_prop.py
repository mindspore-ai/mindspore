"""Import-parity name for ``torch.fx.passes.fake_tensor_prop``.

MindSpore has no fake-tensor subsystem, so ``FakeTensorProp`` can only exist as
an unconstructible name. Importing it remains compatible while an attempted
fake execution fails explicitly instead of running real kernels or returning
incomplete metadata.
"""

_NOT_IMPLEMENTED_MESSAGE = (
    "MSAdapter does not support fake-tensor propagation. "
    "FakeTensorProp requires PyTorch FakeTensor semantics."
)


class FakeTensorProp:
    """Placeholder name with an explicit unsupported execution boundary."""

    def __new__(cls, module, mode=None):
        del module, mode
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)


__all__ = ["FakeTensorProp"]
