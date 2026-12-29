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
"""Public PyNative tests for mint.npu.npu_grouped_dynamic_mx_quant."""
import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint
from mindspore._c_expression import MSContext
from mindspore.mint.npu import npu_grouped_dynamic_mx_quant
from tests.mark_utils import arg_mark


@pytest.fixture(autouse=True)
def _setup_device():
    """Use the supported NPU family for the MX kernels."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
    if "ascend950" not in MSContext.get_instance().get_ascend_soc_version().lower():
        pytest.skip("MX quantization requires Ascend 950.")


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize("dtype", [ms.float16, ms.bfloat16])
@pytest.mark.parametrize("dst, output_type, code, exponent", [
    (23, ms.float8_e5m2, 120, 112),
    (ms.float8_e4m3fn, ms.float8_e4m3fn, 120, 119),
    (296, ms.uint8, 102, 125),
    (297, ms.uint8, 68, 127),
])
def test_grouped_quantized_units(dtype, dst, output_type, code, exponent):
    """
    Feature: MX quantization on Ascend.
    Description: Check encodings of unit blocks in all four destination formats.
    Expectation: The quantized value is the reciprocal of the E8M0 scale.
    """
    x = Tensor(np.ones((63, 128)), dtype)
    groups = Tensor([63], ms.int32)
    y, scale = npu_grouped_dynamic_mx_quant(x=x, group_index=groups, dst_type=dst, dst_type_max=None)
    width = 64 if output_type == ms.uint8 else 128
    assert y.shape == (63, width)
    assert y.dtype == output_type
    np.testing.assert_array_equal(y.view(ms.uint8).asnumpy(), code)
    assert scale.shape == (1, 128, 2)
    assert scale.dtype == ms.uint8
    np.testing.assert_array_equal(scale.asnumpy(), exponent)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize("index_type", [ms.int32, ms.int64])
def test_grouped_defaults(index_type):
    """
    Feature: Row groups with independent scales.
    Description: Change magnitudes at a group boundary inside a 32-row block.
    Expectation: Both groups encode ones after normalization and retain distinct exponents.
    """
    assert mint.npu.npu_grouped_dynamic_mx_quant is npu_grouped_dynamic_mx_quant
    assert "npu_grouped_dynamic_mx_quant" in mint.npu.__all__
    values = np.ones((50, 64), np.float16)
    values[17:] = 4
    y, scale = mint.npu.npu_grouped_dynamic_mx_quant(Tensor(values), Tensor([17, 50], index_type))
    assert y.dtype == ms.float8_e5m2
    np.testing.assert_array_equal(y.view(ms.uint8).asnumpy(), 120)
    expected = np.full((2, 64, 2), 114, np.uint8)
    expected[0, :, 0] = 112
    expected[0, :, 1] = 0
    np.testing.assert_array_equal(scale.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_grouped_requires_scale_algorithm():
    """
    Feature: Required scale algorithm for grouped MX quantization.
    Description: Omit both optional values from the underlying operator by passing None explicitly.
    Expectation: An absent algorithm fails validation even when the destination maximum is absent.
    """
    x = Tensor(np.ones((64, 64), np.float16))
    groups = Tensor([64], ms.int32)
    with pytest.raises(RuntimeError, match="scale_alg"):
        npu_grouped_dynamic_mx_quant(x, groups, scale_alg=None, dst_type_max=None)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize("groups, block", [([[64]], 32), ([64], 64)])
def test_grouped_invalid_parameters(groups, block):
    """
    Feature: Grouped input validation.
    Description: Exercise invalid index rank and unsupported block size.
    Expectation: The interface rejects both invalid calls.
    """
    with pytest.raises(RuntimeError):
        npu_grouped_dynamic_mx_quant(Tensor(np.ones((64, 64), np.float16)), Tensor(groups, ms.int32), blocksize=block)
        ms.runtime.synchronize()
