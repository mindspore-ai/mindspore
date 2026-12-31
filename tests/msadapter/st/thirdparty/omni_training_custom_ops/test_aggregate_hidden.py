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
"""MSAdapter contract and numerical tests for the Omni hidden-state convolution."""

import importlib

import numpy as np
import pytest

from tests.mark_utils import arg_mark


def _entry():
    from mindspore import msadapter as torch

    importlib.import_module("omni_training_custom_ops")
    return torch, torch.ops.custom.npu_aggregate_hidden


def _reference(x, weight, mask):
    """Left pad the sequence and apply the three filter rows from oldest to newest."""
    padded = np.pad(x, ((2, 0), (0, 0), (0, 0)))
    result = sum(padded[k:k + len(x)] * row for k, row in enumerate(weight))
    return result if mask is None else result * mask.T[..., None]


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=320.0)
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
@pytest.mark.parametrize("masked", [False, True])
def test_aggregate_hidden(dtype_name, masked):
    """
    Feature: Causal channel-wise convolution with an optional output mask.
    Description: Use contiguous filters, exercise both mask branches and differentiate the output.
    Expectation: Values agree with the independent padded reference and autograd returns both native gradients.
    """
    torch, entry = _entry()
    dtype = getattr(torch, dtype_name)
    rng = np.random.default_rng(54)
    values = rng.integers(-2, 3, (32, 2, 384)).astype(np.float32)
    filters = rng.integers(-2, 3, (384, 3)).astype(np.float32)
    x = torch.tensor(values, dtype=dtype).npu().requires_grad_(True)
    weight = torch.tensor(filters.T.copy(), dtype=dtype).npu().requires_grad_(True)
    assert weight.is_contiguous()
    mask = rng.integers(0, 2, (2, 32)).astype(bool) if masked else None
    kwargs = {"mask": torch.tensor(mask).npu()} if masked else {}
    output = entry(x, weight, **kwargs)
    assert output.dtype == dtype and output.device.type == "npu" and output.device == x.device
    np.testing.assert_array_equal(output.detach().float().asnumpy(), _reference(values, filters.T, mask))
    dy = torch.ones((2, 32, 384), dtype=dtype, device="npu").transpose(0, 1)
    dx, dw = torch.autograd.grad(output, (x, weight), grad_outputs=dy)
    assert dx.dtype == dw.dtype == dtype and dx.device == dw.device == x.device
    active = np.ones((32, 2, 1), dtype=np.float32) if mask is None else mask.T[..., None].astype(np.float32)
    padded = np.pad(active, ((0, 2), (0, 0), (0, 0)))
    windows = np.stack([padded[k:k + len(values)] for k in (2, 1, 0)])
    np.testing.assert_array_equal(dx.float().asnumpy(), (windows * filters.T[:, None, None, :]).sum(axis=0))
    np.testing.assert_array_equal(dw.float().asnumpy(), (windows * values).sum(axis=(1, 2)))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=256.0)
def test_aggregate_hidden_dispatch():
    """
    Feature: Meta registration and keyword-only mask.
    Description: Invoke the default overload by keyword and check schema errors before execution.
    Expectation: Meta preserves the shape, device and dtype, and a positional mask raises TypeError.
    """
    torch, entry = _entry()
    x = torch.empty((32, 2, 384), dtype=torch.bfloat16, device="meta")
    weight = torch.empty((3, 384), dtype=x.dtype, device="meta")
    output = entry.default(input=x, weight=weight, mask=None)
    assert output.device.type == "meta" and output.shape == x.shape and output.dtype == x.dtype
    with pytest.raises(TypeError):
        entry(x, weight, None)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=320.0)
def test_aggregate_hidden_no_grad():
    """
    Feature: Inference without recording the custom backward.
    Description: Keep the input trainable and disable gradients around the invocation.
    Expectation: The first two tokens reflect zero padding and the output has no gradient history.
    """
    torch, entry = _entry()
    x = torch.ones((32, 2, 384), dtype=torch.float16, device="npu", requires_grad=True)
    weight = torch.ones((3, 384), dtype=x.dtype, device="npu")
    with torch.no_grad():
        y = entry(x, weight)
    assert not y.requires_grad
    np.testing.assert_array_equal(y.float().asnumpy()[:3, 0, 0], [1, 2, 3])
