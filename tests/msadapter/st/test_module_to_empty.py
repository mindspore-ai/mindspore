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
"""Materialization of nested meta modules on Ascend."""

import os

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard')
def test_to_empty_materializes_nested_state():
    """
    Feature: Module.to_empty.
    Description: Materialize a meta module first without recursion and then including its child.
    Expectation: Parameter identity, gradient flags and buffer persistence survive allocation and strict loading.
    """
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device_id)
    target = msa.device("npu", device_id)
    root = msa.nn.Module()
    root.child = msa.nn.Module()
    with msa.device("meta"):
        root.weight = msa.nn.Parameter(msa.empty(2, 3))
        root.child.bias = msa.nn.Parameter(msa.empty(2), requires_grad=False)
        root.child.register_buffer("counter", msa.empty(2, dtype=msa.int64), persistent=False)
        root.register_buffer("optional", None)
    weight = root.weight
    assert weight.is_meta
    assert root.to_empty(device=target, recurse=False) is root
    assert root.weight is weight and weight.device == target and weight.requires_grad
    assert root.child.bias.is_meta and root.child.counter.is_meta
    assert root.to_empty(device=target) is root
    assert root.child.bias.device == target and not root.child.bias.requires_grad
    assert root.child.counter.device == target and root.child.counter.dtype == msa.int64
    assert root.optional is None
    state = {"weight": msa.ones(2, 3, device=target), "child.bias": msa.zeros(2, device=target)}
    root.load_state_dict(state, strict=True)
    assert set(root.state_dict()) == set(state)
    assert root.weight.detach().cpu().numpy().tolist() == [[1.0] * 3] * 2
    assert root.child.bias.detach().cpu().numpy().tolist() == [0.0, 0.0]
