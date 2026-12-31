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
"""Ascend PyNative tests for the Omni mHC post mapping."""

import os
from pathlib import Path

import numpy as np
import pytest

from tests.mark_utils import arg_mark


def _entry():
    import msadapter as torch
    import omni_training_custom_ops

    assert "msa_thirdparty" in Path(omni_training_custom_ops.__file__).parts
    return torch.ops.custom.npu_ai_infra_manifold_constrained_hyper_connection_post


def _values(leading, heads, width):
    """Use binary fractions and a non-symmetric doubly stochastic matrix to expose transposition errors."""
    rng = np.random.default_rng(29)
    identity = np.eye(heads, dtype=np.float32)
    weights = (identity + np.roll(identity, 1, axis=0)) / 2
    return (
        rng.integers(-3, 4, leading + (heads, width)).astype(np.float32) / 4,
        np.broadcast_to(weights, leading + (heads, heads)).copy(),
        rng.integers(-2, 3, leading + (width,)).astype(np.float32) / 4,
        rng.integers(-2, 3, leading + (heads,)).astype(np.float32) / 4,
    )


def _on_device(array, dtype, strided):
    import msadapter as torch

    if not strided:
        return torch.tensor(array, dtype=dtype).npu()
    padded = np.stack((np.zeros_like(array), array), axis=-1).reshape(*array.shape[:-1], -1)
    view = torch.tensor(padded, dtype=dtype).npu()[..., 1::2]
    assert not view.is_contiguous()
    return view


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
@pytest.mark.parametrize("leading,heads,width,strided", [
    ((1,), 4, 384, False),
    ((2, 3), 6, 512, True),
    ((7,), 8, 2560, False),
])
def test_mhc_post_numerics(dtype_name, leading, heads, width, strided):
    """
    Feature: Omni mHC post forward mapping on Ascend.
    Description: Run TND and BSND inputs on a separate stream, including views with a storage offset.
    Expectation: The result matches the residual and post projection for every head.
    """
    import mindspore as ms
    import msadapter as torch

    op = _entry()
    arrays = _values(leading, heads, width)
    dtype = getattr(torch, dtype_name)
    dtypes = (dtype, torch.float32, dtype, torch.float32)
    stream = ms.runtime.Stream()
    with ms.runtime.StreamCtx(stream):
        tensors = [_on_device(a, dt, strided) for a, dt in zip(arrays, dtypes)]
        result = op(*tensors)
    stream.synchronize()

    x, h_res, h_out, h_post = arrays
    expected = h_res.swapaxes(-1, -2) @ x + h_post[..., None] * h_out[..., None, :]
    assert result.device.type == "npu" and result.device.index == int(os.environ.get("DEVICE_ID", "0"))
    assert result.dtype == dtype
    assert tuple(result.shape) == expected.shape
    np.testing.assert_array_equal(result.astype(ms.float32).asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("leading", [(3,), (2, 3)])
def test_mhc_post_meta_and_schema(leading):
    """
    Feature: Omni mHC post forward schema and Meta dispatch.
    Description: Bind names out of order through the default overload and check invalid calls.
    Expectation: The output metadata matches the schema and all tensor inputs are mandatory.
    """
    import msadapter as torch

    op = _entry()
    assert op.default is op
    x = torch.empty(leading + (4, 384), dtype=torch.float16, device="meta")
    h_res = torch.empty(leading + (4, 4), dtype=torch.float32, device="meta")
    h_out = torch.empty(leading + (384,), dtype=x.dtype, device="meta")
    h_post = torch.empty(leading + (4,), dtype=torch.float32, device="meta")
    result = op.default(h_post=h_post, x=x, h_out=h_out, h_res=h_res)
    assert result.device.type == "meta"
    assert (result.shape, result.dtype) == (x.shape, x.dtype)
    with pytest.raises(TypeError, match="h_post"):
        op(x, h_res, h_out)
    with pytest.raises(TypeError, match="Tensor"):
        op(x, None, h_out, h_post)
