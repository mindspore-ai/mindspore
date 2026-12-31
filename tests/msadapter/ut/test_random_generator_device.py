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
"""Regression coverage for deriving the random result device from a generator."""

from unittest.mock import patch

import mindspore as ms
import mindspore.msadapter.ops.random as random_ops
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_resolve_generator_device_helper():
    """
    Feature: random generator device resolution.
    Description: Resolve the result device from an explicit CPU generator.
    Expectation: An omitted device follows the generator; an explicit device wins.
    """
    generator = msa.Generator(device="cpu")
    resolve = getattr(random_ops, "_resolve_generator_device")
    assert resolve(None, generator) == "CPU"
    assert resolve("CPU", generator) == "CPU"
    assert resolve(None, None) is None


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_randn_infers_device_from_generator():
    """
    Feature: torch.randn generator device inference.
    Description: Call randn with a CPU generator and no explicit device.
    Expectation: The mint.randn device argument becomes CPU.
    """
    ms.set_device("CPU")
    generator = msa.Generator(device="cpu")
    dummy = msa.tensor([0.0, 0.0])
    with patch.object(random_ops.mindspore.mint, "randn", return_value=dummy) as mint_randn:
        msa.randn(2, generator=generator)
    assert mint_randn.call_args.kwargs["device"] == "CPU"
    assert mint_randn.call_args.kwargs["generator"] is generator


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_rand_and_randperm_infer_device_from_generator():
    """
    Feature: torch.rand / torch.randperm generator device inference.
    Description: Call rand and randperm with a CPU generator and no explicit device.
    Expectation: Both forward device='CPU' to the mint implementations.
    """
    ms.set_device("CPU")
    generator = msa.Generator(device="cpu")
    dummy = msa.tensor([1.0, 2.0])
    with patch.object(random_ops.mindspore.mint, "rand", return_value=dummy) as mint_rand:
        msa.rand(2, generator=generator)
    assert mint_rand.call_args.kwargs["device"] == "CPU"
    assert mint_rand.call_args.kwargs["generator"] is generator
    with patch.object(random_ops.mindspore.mint, "randperm", return_value=dummy) as mint_randperm:
        msa.randperm(2, generator=generator)
    assert mint_randperm.call_args.kwargs["device"] == "CPU"
    assert mint_randperm.call_args.kwargs["generator"] is generator
