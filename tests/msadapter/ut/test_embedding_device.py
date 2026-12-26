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
"""Embedding device contracts while Ascend is the default device."""

import os

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize("device", ["meta", "cpu", "npu"])
@pytest.mark.parametrize("dtype", [msa.float32, msa.float16])
@pytest.mark.parametrize("padding_idx", [None, 0, -1])
def test_embedding_device_under_ascend_context(device, dtype, padding_idx):
    """Explicit devices apply to weights, padding initialization and lookup results."""
    with ms.DeviceCtx("Ascend", int(os.environ.get("DEVICE_ID", "0"))):
        module = msa.nn.Embedding(4, 3, device=device, dtype=dtype, padding_idx=padding_idx)
        ms.runtime.synchronize()
        assert module.weight.device.type == device and module.weight.dtype == dtype
        assert module.weight.requires_grad and module.weight.is_leaf
        if device == "meta":
            assert module.weight.is_meta
            return
        values = module.weight.asnumpy()
        assert np.isfinite(values).all() and np.std(values.astype(np.float32)) > 0
        if padding_idx is not None:
            np.testing.assert_array_equal(values[padding_idx], np.zeros(3))
        indices = msa.tensor([1, 1], dtype=msa.int64, device="cpu").to(device)
        assert indices.device.type == device
        output = module(indices)
        assert output.device.type == device
        np.testing.assert_array_equal(output.asnumpy(), values[[1, 1]])
