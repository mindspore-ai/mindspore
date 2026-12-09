"""Capability queries for the unsupported MPS backend."""


def is_built() -> bool:
    """Return False because MSAdapter is not built with MPS support."""
    return False


def is_available() -> bool:
    """Return False because MSAdapter cannot execute on MPS devices."""
    return False
