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
"""Ascend checks for the MSAdapter four-stream cMHC Pre binding."""
import os
from importlib import import_module
from itertools import permutations

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as torch
from tests.mark_utils import arg_mark

# MSAdapter installs the compatibility package path when imported.
mhc_pre_cmhc = import_module("cann_ops_transformer_cmhc.ops").mhc_pre_cmhc


def _inputs(dtype, batched):
    """Create synthetic four-stream inputs on the assigned Ascend device."""
    card = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", card)
    device = f"npu:{card}"
    rng = np.random.default_rng(73)

    def make(shape, kind=torch.float32):
        data = rng.normal(0, 0.05, shape).astype(np.float32)
        return torch.from_numpy(data).to(device).to(dtype=kind).requires_grad_(True)

    width = 3072
    tokens = (1, 16) if batched else (16,)
    mats = np.eye(4, dtype=np.float32)[list(permutations(range(4)))]
    return (make((*tokens, 4, width), dtype), make((32, 4 * width)), make((3,)), make((32,)),
            torch.from_numpy(mats).to(device))


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=0.2)
def test_cmhc_pre_validation():
    """
    Feature: cMHC Pre input checks.
    Description: Reject malformed projections and trainable permutation matrices before dispatch.
    Expectation: Raise a specific ValueError for each input.
    """
    x, phi, alpha, bias, perm = _inputs(torch.bfloat16, True)
    with pytest.raises(ValueError, match="phi"):
        mhc_pre_cmhc(x, phi[:-1], alpha, bias, perm)
    with pytest.raises(ValueError, match="perm_mats"):
        mhc_pre_cmhc(x, phi, alpha, bias, perm.requires_grad_(True))


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=0.2)
@pytest.mark.parametrize("batched", [True, False])
def test_cmhc_pre_autograd(batched):
    """
    Feature: Fused cMHC Pre training on Ascend with the CANN cMHC package.
    Description: Compare inference and automatic differentiation against explicit kernel calls.
    Expectation: Three public results and four gradients match, including unused output gradients.
    """
    native = import_module("mindspore.msa_thirdparty._cmhc_pre")

    inputs = _inputs(torch.bfloat16 if batched else torch.float16, batched)
    x, phi, alpha, _, perm = inputs
    with torch.no_grad():
        try:
            hidden, post, res, inv, mix, pre, coeff = native.forward(*inputs, 1e-6, 1e-6)
        except RuntimeError as exc:
            if "Cannot resolve aclnnMhcPreCmhc" in str(exc):
                pytest.skip("CANN cMHC operators are not installed")
            raise
        inference = mhc_pre_cmhc(*inputs)
        assert len(inference) == 3
        for actual, ref in zip(inference, (hidden, post, res)):
            assert not actual.requires_grad
            assert torch.equal(actual, ref)
        dh = torch.ones_like(hidden)
        dp = torch.ones_like(post) if batched else torch.zeros_like(post)
        dr = torch.ones_like(res) if batched else torch.zeros_like(res)
        expected = native.backward(x, phi, alpha, dh, dp, dr.unflatten(-1, (4, 4)),
                                      inv.unsqueeze(-1), mix, pre, post, perm, coeff, 1e-6)
    outputs = mhc_pre_cmhc(*inputs)
    assert all(out.requires_grad for out in outputs)
    loss = outputs[0].float().sum()
    if batched:
        loss = loss + outputs[1].sum() + outputs[2].sum()
    loss.backward()
    assert len(expected) == 4
    for tensor, ref in zip(inputs[:4], expected):
        assert tensor.grad is not None
        assert tensor.grad.dtype == ref.dtype
        np.testing.assert_allclose(tensor.grad.float().cpu().numpy(), ref.float().cpu().numpy(),
                                   rtol=1e-4, atol=1e-5, equal_nan=False)
