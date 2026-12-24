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
"""Dispatch contracts for ordinary TopK calls, without device kernels."""
from contextvars import Context
from unittest.mock import patch

import pytest
from mindspore import msadapter as msa
import torch  # pylint: disable=wrong-import-order
from torch.utils._python_dispatch import (  # pylint: disable=wrong-import-order
    TorchDispatchMode, is_in_torch_dispatch_mode,
)


class _Observe(TorchDispatchMode):
    def __init__(self, events):
        # Some checkpoint modes do not call the base constructor.
        self.events = events

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.events.append((func, types, args, kwargs))
        return func(*args, **kwargs)


def test_topk_nested_modes():
    """
    Feature: TopK mode dispatch.
    Description: Nest the same mode twice and redispatch function and method calls.
    Expectation: Each level sees the stable overload once and the backend runs once per call.
    """
    events = []
    mode = _Observe(events)
    source = object()
    op = torch.ops.aten.topk.default
    assert op is torch.ops.aten.topk.default
    with patch.object(op, "_op", return_value=(4, 1)) as backend:
        with mode, mode:
            assert is_in_torch_dispatch_mode(False)
            assert not Context().run(is_in_torch_dispatch_mode)
            assert torch.topk(source, 1).values == 4
            assert msa.Tensor.topk(source, 1, 0, False, False).indices == 1
        assert not is_in_torch_dispatch_mode()
        assert backend.call_count == 2
    assert events == [(op, (object,), (source, 1, -1, True, True), {})] * 2 + [
        (op, (object,), (source, 1, 0, False, False), {})] * 2


def test_topk_mode_exception():
    """
    Feature: Mode stack restoration.
    Description: Raise inside the backend under a mode and retry.
    Expectation: The exception propagates, the next call is observed, and exit clears the mode.
    """
    events = []
    with patch.object(torch.ops.aten.topk.default, "_op", side_effect=[ValueError("bad k"), (1, 0)]):
        with _Observe(events):
            with pytest.raises(ValueError, match="bad k"):
                torch.topk(object(), 2)
            assert torch.topk(object(), 1).indices == 0
    assert len(events) == 2
    assert not is_in_torch_dispatch_mode()
