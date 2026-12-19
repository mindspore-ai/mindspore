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
"""Contract test for the msadapter._dynamo.eval_frame export."""

from mindspore import msadapter as msa

# Checkpoint FQN traversal reaches the private Dynamo namespace through msadapter.
# pylint: disable=protected-access


def test_eval_frame_is_exported():
    """
    Feature: Dynamo package exports.
    Description: Import msadapter as checkpoint FQN traversal does and access its Dynamo namespace.
    Expectation: The Dynamo package exposes eval_frame and OptimizedModule as a usable isinstance target.
    """
    assert "eval_frame" in vars(msa._dynamo)
    optimized_cls = msa._dynamo.eval_frame.OptimizedModule
    assert isinstance(optimized_cls, type)
    assert optimized_cls.__name__ == "OptimizedModule"
    assert isinstance(optimized_cls(), optimized_cls)
    assert not isinstance(object(), optimized_cls)
