"""Explicit boundary for PyTorch Dynamo source metadata."""


_NOT_IMPLEMENTED_MESSAGE = (
    "MSAdapter does not support PyTorch Dynamo source metadata for fake tracing."
)


class LocalSource:
    """Expose the local-source name while rejecting unsupported tracing use."""

    def __init__(self, local_name):
        del local_name
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)


__all__ = ["LocalSource"]
