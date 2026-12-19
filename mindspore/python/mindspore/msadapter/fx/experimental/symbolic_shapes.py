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
