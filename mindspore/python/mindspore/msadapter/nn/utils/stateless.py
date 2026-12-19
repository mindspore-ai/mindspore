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
"""Explicit boundary for PyTorch stateless module parameter rebinding."""

from contextlib import AbstractContextManager


_NOT_IMPLEMENTED_MESSAGE = (
    "MSAdapter does not support PyTorch stateless module rebinding. "
    "Graph compilation requires a PyTorch tracing runtime."
)


class _UnsupportedReparametrization(AbstractContextManager):
    """Context manager that rejects unsupported parameter rebinding on entry."""

    def __enter__(self):
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)

    def __exit__(self, exc_type, exc_value, traceback):
        return False


def _reparametrize_module(
    module,
    parameters_and_buffers,
    tie_weights=False,
    strict=False,
    stack_weights=False,
):
    """Return a context manager that rejects unsupported parameter rebinding."""
    del module, parameters_and_buffers, tie_weights, strict, stack_weights
    return _UnsupportedReparametrization()


__all__ = ["_reparametrize_module"]
