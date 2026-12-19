"""Explicit boundary for PyTorch proxy-tensor graph tracing.

MindSpore does not provide the PyTorch proxy-tensor tracer.  AttnRes imports
``make_fx`` while its optional graph compiler is disabled, so keep the import
boundary available and fail clearly if tracing is requested.
"""

from collections.abc import Callable, Mapping
from typing import Any


_NOT_IMPLEMENTED_MESSAGE = (
    "MSAdapter does not support PyTorch proxy-tensor tracing. "
    "Graph compilation requires a PyTorch tracing runtime."
)


def make_fx(
    f: Callable[..., Any],
    decomposition_table: Mapping[Any, Callable[..., Any]] | None = None,
    tracing_mode: str = "real",
    _allow_non_fake_inputs: bool = False,
    *,
    pre_dispatch: bool = False,
    record_module_stack: bool = False,
    _allow_fake_constant: bool = False,
    _error_on_data_dependent_ops: bool = True,
    record_stack_traces: bool = False,
    proxy_module_inputs: bool = False,
    _disable_torch_fn_metadata_mode: bool = False,
):
    """Expose PyTorch's ``make_fx`` signature and reject unsupported tracing."""
    del (
        f,
        decomposition_table,
        tracing_mode,
        _allow_non_fake_inputs,
        pre_dispatch,
        record_module_stack,
        _allow_fake_constant,
        _error_on_data_dependent_ops,
        record_stack_traces,
        proxy_module_inputs,
        _disable_torch_fn_metadata_mode,
    )
    raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)


__all__ = ["make_fx"]
