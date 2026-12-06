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
"""Ascend coverage for Adapter module state export and serialization."""

import io
import os

import numpy as np

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard")
def test_state_dict_keeps_device_and_round_trips():
    """
    Feature: Module state_dict device and autograd contract.
    Description: Export an Ascend parameter and buffer, serialize them and restore a fresh module.
    Expectation: Export keeps the device, honors keep_vars and shares storage;
                 CPU checkpoint values load into NPU tensors.
    """
    ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))
    ms.set_context(mode=ms.PYNATIVE_MODE)
    module = msa.nn.Module()
    module.weight = msa.nn.Parameter(msa.tensor([1.0, 2.0]))
    module.register_buffer("running", msa.tensor([3.0, 4.0], requires_grad=True))
    module.to("npu")
    state = module.state_dict()
    retained = module.state_dict(keep_vars=True)
    for name in ("weight", "running"):
        source = getattr(module, name)
        assert source.device.type == "npu"
        assert state[name].device == source.device
        assert not state[name].requires_grad
        assert retained[name] is source
        assert source.requires_grad
        np.testing.assert_array_equal(state[name].asnumpy(), source.asnumpy())

    with msa.no_grad():
        module.weight.copy_(msa.tensor([5.0, 6.0]).to("npu"))
    np.testing.assert_array_equal(state["weight"].asnumpy(), [5.0, 6.0])
    stream = io.BytesIO()
    msa.save(state, stream)
    stream.seek(0)
    restored = msa.load(stream, map_location="cpu", weights_only=True)
    for value in restored.values():
        assert value.device.type == "cpu"
    target = msa.nn.Module()
    target.weight = msa.nn.Parameter(msa.tensor([0.0, 0.0]))
    target.register_buffer("running", msa.tensor([0.0, 0.0]))
    target.to("npu")
    result = target.load_state_dict(restored)
    assert not result.missing_keys
    assert not result.unexpected_keys
    for name in ("weight", "running"):
        actual = getattr(target, name)
        assert actual.device.type == "npu"
        np.testing.assert_array_equal(actual.asnumpy(), state[name].asnumpy())
