# Copyright (c) Meta Platforms, Inc. and affiliates
"""Pipeline parallel APIs, loaded independently of the backward helpers."""
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._IR import Pipe, pipe_split, pipeline, SplitPoint
    from .schedules import (
        _ScheduleForwardOnly,
        Schedule1F1B,
        ScheduleGPipe,
        ScheduleInterleaved1F1B,
        ScheduleInterleavedZeroBubble,
        ScheduleLoopedBFS,
    )
    from .stage import build_stage, PipelineStage


_EXPORTS = {
    "Pipe": "._IR",
    "pipe_split": "._IR",
    "SplitPoint": "._IR",
    "pipeline": "._IR",
    "PipelineStage": ".stage",
    "build_stage": ".stage",
    "Schedule1F1B": ".schedules",
    "ScheduleGPipe": ".schedules",
    "ScheduleInterleaved1F1B": ".schedules",
    "ScheduleLoopedBFS": ".schedules",
    "ScheduleInterleavedZeroBubble": ".schedules",
}

__all__ = list(_EXPORTS)


def __getattr__(name):  # pylint: disable=invalid-name
    """Resolve only the requested feature and propagate its import errors."""
    module = ".schedules" if name == "_ScheduleForwardOnly" else _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__():  # pylint: disable=invalid-name
    """Keep lazy exports visible to introspection."""
    return sorted(set(globals()) | set(__all__) | {"_ScheduleForwardOnly"})
