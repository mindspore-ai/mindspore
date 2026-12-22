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
"""Ascend regression tests for MSAdapter mHC Post differentiation."""
import os
from importlib import import_module

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as torch
from tests.mark_utils import arg_mark


def _inputs(batched, partial):
    """Create synthetic inputs and a non-contiguous upstream gradient."""
    card = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", card)
    rng = np.random.default_rng(825)
    dtype = torch.bfloat16 if batched else torch.float16
    tokens = (2, 8) if batched else (16,)
    width = 3072

    def make(shape, kind=torch.float32):
        data = rng.normal(0, 0.05, shape).astype(np.float32)
        return torch.from_numpy(data).to(f"npu:{card}").to(dtype=kind)

    inputs = (make((*tokens, 4, width), dtype), make((*tokens, 4, 4)),
              make((*tokens, width), dtype), make((*tokens, 4)))
    for index, tensor in enumerate(inputs):
        tensor.requires_grad_(not partial or index == 2)
    upstream = make((*tokens, width, 4), dtype).transpose(-1, -2)
    return inputs, upstream


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=0.2)
@pytest.mark.parametrize("batched,partial", [(False, False), (True, True)])
def test_mhc_post_grad(batched, partial):
    """
    Feature: First-order differentiation of the native mHC Post operator.
    Description: Compare autograd and explicit backward for a non-symmetric residual matrix.
    Expectation: Requested gradients match exactly and frozen inputs receive no gradients.
    """
    inputs, upstream = _inputs(batched, partial)
    ops = import_module("cann_ops_transformer.ops")
    with torch.no_grad():
        reference = ops.mhc_post(*inputs)
        expected = ops.mhc_post_backward(upstream.contiguous(), *inputs)
    assert not reference.requires_grad
    output = ops.mhc_post(*inputs)
    assert output.requires_grad
    np.testing.assert_array_equal(output.float().asnumpy(), reference.float().asnumpy())
    output.backward(upstream)
    assert len(expected) == len(inputs)
    for tensor, grad in zip(inputs, expected):
        if not tensor.requires_grad:
            assert tensor.grad is None
            continue
        assert tensor.grad is not None
        assert tensor.grad.dtype == grad.dtype
        assert tensor.grad.shape == grad.shape
        np.testing.assert_array_equal(tensor.grad.float().asnumpy(), grad.float().asnumpy())
