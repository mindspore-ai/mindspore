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
"""Ascend coverage for preallocated BF16 matrix products in MSAdapter."""
import os

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


def _matrix(rng, shape):
    """Generate reproducible nonuniform BF16 data on the active device."""
    return msa.from_numpy(rng.standard_normal(shape, dtype=np.float32)).to("npu").to(msa.bfloat16)


def _bytes(tensor):
    """Preserve every BF16 bit during comparison."""
    return tensor.contiguous().view(msa.uint8).cpu().numpy().copy()


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.2)
@pytest.mark.parametrize("batch", [(), (3,)])
def test_matmul_out_reuse(batch):
    """
    Feature: Ascend MSAdapter matmul with out.
    Description: Reuse one output for two different BF16 products and observe it through an existing view.
    Expectation: Each call returns the original buffer and matches ordinary matmul bit for bit.
    """
    ms.set_device("Ascend", int(os.getenv("DEVICE_ID", "0")))
    rng = np.random.default_rng(2026)
    with msa.no_grad():
        x = _matrix(rng, batch + (32, 64))
        out = _matrix(rng, batch + (32, 48))
        alias = out.view(-1)
        pointer = out.data_ptr()
        for _ in range(2):
            y = _matrix(rng, batch + (64, 48))
            expected = _bytes(msa.matmul(x, y))
            version = out._version  # pylint: disable=protected-access
            assert msa.matmul(x, y, out=out) is out
            assert out.data_ptr() == pointer
            assert out._version == version + 1  # pylint: disable=protected-access
            np.testing.assert_array_equal(_bytes(alias).reshape(expected.shape), expected)


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.2)
def test_matmul_out_overlap():
    """
    Feature: Safe MSAdapter matmul output aliasing.
    Description: Write a product to the left operand, the right operand or an overlapping contiguous slice.
    Expectation: No operand is overwritten before the product has been computed.
    """
    ms.set_device("Ascend", int(os.getenv("DEVICE_ID", "0")))
    rng = np.random.default_rng(879)
    with msa.no_grad():
        base = _matrix(rng, (4, 64, 64))
        x, y = base[:3], _matrix(rng, (3, 64, 64))
        for out in (x, y, base[1:]):
            expected = _bytes(msa.matmul(x, y))
            assert msa.matmul(x, y, out=out) is out
            np.testing.assert_array_equal(_bytes(out), expected)
