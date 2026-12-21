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

import pytest

from mindspore import msadapter  # noqa: F401  # pylint: disable=unused-import
from mindspore.utils.ms_dispatch import MsDispatchMode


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
