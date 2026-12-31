# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Explicit boundary for PyTorch proxy-tensor graph tracing.

MindSpore does not provide the PyTorch proxy-tensor tracer.  AttnRes imports
``make_fx`` while its optional graph compiler is disabled, so keep the import
boundary available and fail clearly if tracing is requested.
"""

from collections.abc import Callable, Mapping
from typing import Any, Optional


_NOT_IMPLEMENTED_MESSAGE = (
    "MSAdapter does not support PyTorch proxy-tensor tracing. "
    "Graph compilation requires a PyTorch tracing runtime."
)


# PyTorch uses these private keyword names in its public signature.
# pylint: disable=invalid-name
def make_fx(
    f: Callable[..., Any],
    decomposition_table: Optional[Mapping[Any, Callable[..., Any]]] = None,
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


# pylint: enable=invalid-name


def get_proxy_mode() -> None:
    """Return the active proxy-tensor mode, or ``None`` when no proxy mode is active.

    MSAdapter does not implement proxy-tensor tracing, so a proxy mode can never
    be active. Callers that use this query to skip symbolic-tracing work without
    entering ``make_fx`` behave the same as PyTorch in eager mode.
    """
    return None


__all__ = ["get_proxy_mode", "make_fx"]
