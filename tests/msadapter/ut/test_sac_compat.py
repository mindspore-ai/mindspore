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
"""Eager-mode imports and device queries used by HyperParallel SAC."""

import numpy as np
import pytest

from mindspore import msadapter  # noqa: F401  # pylint: disable=unused-import
from mindspore.utils.ms_dispatch import MsDispatchMode
import torch  # pylint: disable=wrong-import-order


class _ForwardMode(MsDispatchMode):
    """Run eager operations through the native dispatch mode."""

    def __ms_dispatch__(self, func, args, kwargs=None):
        return func(*args, **(kwargs or {}))


@pytest.fixture(autouse=True)
def _active_mode():
    with _ForwardMode():
        yield


def test_sac_fx_metadata(monkeypatch):
    """
    Feature: FX metadata used by selective activation checkpointing.
    Description: Set the recompute policy through the torch proxy.
    Expectation: The adapter module sees the same dictionary and policy.
    """
    import torch.fx.traceback as fx_traceback
    from msadapter.fx.traceback import current_meta

    assert fx_traceback.current_meta is current_meta
    policy = object()
    monkeypatch.setitem(fx_traceback.current_meta, "recompute", policy)
    assert current_meta["recompute"] is policy


def test_sac_is_fun():
    """
    Feature: Functional tensor detection in eager mode.
    Description: Call is_fun through the torch proxy on a regular tensor and None.
    Expectation: Both inputs stay on the eager path.
    """
    from torch._functorch._aot_autograd.functional_utils import is_fun
    from msadapter._functorch._aot_autograd.functional_utils import is_fun as adapter_is_fun

    assert is_fun is adapter_is_fun
    assert is_fun(torch.from_numpy(np.ones(2, dtype=np.float32))) is False
    assert is_fun(None) is False


def test_sac_ignored_device():
    """
    Feature: Device queries ignored by selective activation checkpointing.
    Description: Resolve prim.device.default repeatedly and query a tensor by position and keyword.
    Expectation: The overload stays in the ignore set and returns the actual device.
    """
    from torch._ops import OpOverload, OpOverloadPacket

    assert isinstance(torch.ops.prim.device, OpOverloadPacket)
    op = torch.ops.prim.device.default
    assert isinstance(op, OpOverload)
    assert torch.ops.prim.device.default is op
    assert torch.ops.prim.device.default in {op}
    tensor = torch.from_numpy(np.ones(2, dtype=np.float32))
    assert op(tensor) == tensor.device
    assert op(a=tensor) == tensor.device
    assert torch.ops.prim.device(tensor) == tensor.device
