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
"""Explicit boundary for PyTorch Dynamo source metadata."""


_NOT_IMPLEMENTED_MESSAGE = (
    "MSAdapter does not support PyTorch Dynamo source metadata for fake tracing."
)


class LocalSource:
    """Expose the local-source name while rejecting unsupported tracing use."""

    def __init__(
        self,
        local_name,
        is_input=False,
        dynamism=None,
        is_derefed_cell_contents=False,
        is_varargs=False,
        is_varkw=False,
    ):
        del local_name, is_input, dynamism, is_derefed_cell_contents, is_varargs, is_varkw
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)


__all__ = ["LocalSource"]
