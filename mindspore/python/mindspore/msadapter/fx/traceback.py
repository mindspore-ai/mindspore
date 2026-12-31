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
"""Metadata slot for eager SAC imports. MSAdapter does not trace FX graphs."""

from contextlib import contextmanager


_NOT_IMPLEMENTED_MESSAGE = (
    "MSAdapter does not support PyTorch FX node metadata tracing. "
    "Graph compilation requires a PyTorch FX tracing runtime."
)


@contextmanager
def preserve_node_meta(enable=True):
    """Reject enabled FX metadata capture and preserve PyTorch's disabled no-op."""
    if not enable:
        yield
        return
    raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)


current_meta = {}


def get_current_meta():
    """Return the metadata mapping shared by Torch FX tracing helpers.

    MSAdapter does not trace FX graphs, but eager users such as HyperParallel's
    ``parallel_region`` still annotate and restore entries in this dictionary.
    """
    return current_meta


__all__ = ["current_meta", "get_current_meta", "preserve_node_meta"]
