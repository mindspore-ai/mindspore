"""Explicit boundary for PyTorch symbolic-shape tracing helpers."""

from enum import Enum


_NOT_IMPLEMENTED_MESSAGE = (
    "MSAdapter does not support PyTorch symbolic-shape tracing. "
    "Graph compilation requires a PyTorch tracing runtime."
)


class DimDynamic(Enum):
    """PyTorch symbolic-dimension policy values used by AttnRes imports."""

    DYNAMIC = 0
    DUCK = 1
    STATIC = 2
    UNBACKED = 3
    INFER_STRIDE = 4


class ShapeEnv:
    """Placeholder with an explicit unsupported-construction boundary."""

    def __init__(self, *args, **kwargs):
        del args, kwargs
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)


class StatelessSymbolicContext:
    """Placeholder with an explicit unsupported-construction boundary."""

    def __init__(self, *args, **kwargs):
        del args, kwargs
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)


__all__ = ["DimDynamic", "ShapeEnv", "StatelessSymbolicContext"]
