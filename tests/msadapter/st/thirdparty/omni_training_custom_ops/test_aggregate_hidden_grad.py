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
"""Direct first-order gradient checks for Omni hidden aggregation on Ascend."""

import importlib

import numpy as np
import pytest

from tests.mark_utils import arg_mark


def _entry():
    from mindspore import msadapter as torch

    importlib.import_module("omni_training_custom_ops")
    return torch, torch.ops.custom.npu_aggregate_hidden_grad


def _reference(dy, x, weight):
    """Accumulate one contribution per token and lag in exact, small integers."""
    dx = np.zeros_like(x)
    dw = np.zeros_like(weight)
    for lag in range(3):
        source = x[:len(x) - lag]
        dx[:len(source)] += dy[lag:] * weight[2 - lag]
        dw[2 - lag] = (dy[lag:] * source).sum(axis=(0, 1))
    return dx, dw


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=320.0)
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
@pytest.mark.parametrize("masked", [False, True])
def test_aggregate_hidden_grad(dtype_name, masked):
    """
    Feature: Explicit gradients of Omni hidden aggregation.
    Description: Run both optional mask paths and check input and filter gradients independently.
    Expectation: Both gradients match the causal reference exactly on the input device and dtype.
    """
    torch, entry = _entry()
    dtype = getattr(torch, dtype_name)
    rng = np.random.default_rng(13)
    x = rng.integers(-2, 3, (32, 2, 384)).astype(np.float32)
    weight = rng.integers(-2, 3, (3, 384)).astype(np.float32)
    dy = rng.integers(-1, 2, x.shape).astype(np.float32)
    mask = rng.integers(0, 2, (2, 32)).astype(bool)

    def tensor(values):
        return torch.tensor(values, dtype=dtype).npu()

    args = tensor(dy), tensor(x), tensor(weight)
    if masked:
        actual = entry(*args, mask=torch.tensor(mask).npu())
        dy = dy * mask.T[..., None]
    else:
        actual = entry.default(*args)
    assert isinstance(actual, tuple) and len(actual) == 2
    for result, expected in zip(actual, _reference(dy, x, weight)):
        assert result.device == args[1].device and result.device.type == "npu"
        assert result.dtype == dtype
        np.testing.assert_array_equal(result.float().asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=256.0)
def test_aggregate_hidden_grad_dispatch():
    """
    Feature: Omni aggregation gradient schema and dispatch.
    Description: Check keyword-only mask binding and the absence of an upstream gradient Meta kernel.
    Expectation: A positional mask is rejected and Meta tensors cannot reach PrivateUse1.
    """
    torch, entry = _entry()
    x = torch.empty((32, 2, 384), dtype=torch.float16, device="npu")
    weight = torch.empty((3, 384), dtype=x.dtype, device="npu")
    with pytest.raises(TypeError):
        entry(x, x, weight, None)
    meta = torch.empty((32, 2, 384), dtype=x.dtype, device="meta")
    with pytest.raises(RuntimeError, match="No Meta implementation"):
        entry(meta, meta, torch.empty((3, 384), dtype=x.dtype, device="meta"))
