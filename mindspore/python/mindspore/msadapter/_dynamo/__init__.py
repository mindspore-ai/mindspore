"""Dynamo compatibility namespace for the Torch frontend."""
from ..compiler import disable

from .decorators import (
    allow_in_graph,
    assume_constant_result,
    # disable,
    # disallow_in_graph,
    # dont_skip_tracing,
    forbid_in_graph,
    # graph_break,
    mark_dynamic,
    # mark_static,
    mark_static_address,
    # maybe_mark_dynamic,
    # nonstrict_trace,
    # patch_dynamo_config,
    # run,
    # set_fullgraph,
    # set_stance,
    # skip_frame,
    # substitute_in_graph,
)

from . import config
from . import _trace_wrapped_higher_order_op
from . import eval_frame

__all__ = [
    "allow_in_graph",
    "assume_constant_result",
    "disable",
    "forbid_in_graph",
    "mark_dynamic",
    "mark_static_address",
    "eval_frame",
]
