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
"""Explicit boundary for PyTorch FX deferred runtime assertions."""


_NOT_IMPLEMENTED_MESSAGE = (
    "MSAdapter does not support PyTorch FX deferred runtime assertions. "
    "Graph compilation requires a PyTorch symbolic-shape runtime."
)


def insert_deferred_runtime_asserts(gm, shape_env, name, export=False):
    """Reject unsupported runtime-assert graph rewriting explicitly."""
    del gm, shape_env, name, export
    raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)


__all__ = ["insert_deferred_runtime_asserts"]
