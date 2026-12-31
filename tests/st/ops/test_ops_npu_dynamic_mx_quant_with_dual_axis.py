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
"""Public PyNative tests for mint.npu.npu_dynamic_mx_quant_with_dual_axis."""
import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint
from mindspore._c_expression import MSContext
from mindspore.mint.npu import npu_dynamic_mx_quant_with_dual_axis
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
def test_dual_axis_quantized_units(dtype, dst, output_type, code, exponent):
    """
    Feature: Dual-axis MX quantization on Ascend.
    Description: Quantize blocks of ones, checking the actual bytes along both axes.
    Expectation: Each value encodes a power of two and each E8M0 scale encodes its reciprocal.
    """
    x = Tensor(np.ones((2, 64, 128)), dtype)
    y1, s1, y2, s2 = npu_dynamic_mx_quant_with_dual_axis(input=x, dst_type=dst, dst_type_max=None)
    width = 64 if output_type == ms.uint8 else 128
    for result in (y1, y2):
        assert result.shape == (2, 64, width)
        assert result.dtype == output_type
        np.testing.assert_array_equal(result.view(ms.uint8).asnumpy(), code)
    assert s1.shape == (2, 64, 2, 2)
    assert s2.shape == (2, 1, 128, 2)
    for scale in (s1, s2):
        assert scale.dtype == ms.uint8
        np.testing.assert_array_equal(scale.asnumpy(), exponent)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_dual_axis_defaults():
    """
    Feature: Public dual-axis quantization contract.
    Description: Exercise both imports and distinguish the axes using blocks with unequal magnitudes.
    Expectation: FP4 is packed along the last dimension and scales reflect the selected axis.
    """
    assert mint.npu.npu_dynamic_mx_quant_with_dual_axis is npu_dynamic_mx_quant_with_dual_axis
    assert "npu_dynamic_mx_quant_with_dual_axis" in mint.npu.__all__
    values = np.ones((64, 64), np.float16)
    values[:, 32:] = 4
    y1, s1, y2, s2 = mint.npu.npu_dynamic_mx_quant_with_dual_axis(Tensor(values))
    assert y1.shape == y2.shape == (64, 32)
    np.testing.assert_array_equal(y1.asnumpy(), 102)
    np.testing.assert_array_equal(y2.asnumpy(), 102)
    np.testing.assert_array_equal(s1.asnumpy(), np.tile([125, 127], (64, 1, 1)))
    expected = np.full((1, 64, 2), 125, np.uint8)
    expected[:, 32:, :] = 127
    np.testing.assert_array_equal(s2.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_dual_axis_asymmetric_encodings():
    """
    Feature: Ordering of the two quantized outputs.
    Description: An isolated maximum changes one row block and one column block.
    Expectation: The E5M2 encodings differ at off-diagonal positions in the affected blocks.
    """
    values = np.ones((64, 64), np.float16)
    values[0, 0] = 4
    y1, scale1, y2, scale2 = npu_dynamic_mx_quant_with_dual_axis(Tensor(values), dst_type=23)
    # The block containing four uses 2**-13 instead of 2**-15. Ones encode as 8192 instead of 32768.
    expected = np.full((64, 64), 120, np.uint8)
    expected[0, 1:32] = 112
    np.testing.assert_array_equal(y1.view(ms.uint8).asnumpy(), expected)
    np.testing.assert_array_equal(y2.view(ms.uint8).asnumpy(), expected.T)
    scales = np.full((64, 1, 2), 112, np.uint8)
    scales[0, 0, 0] = 114
    np.testing.assert_array_equal(scale1.asnumpy(), scales)
    np.testing.assert_array_equal(scale2.asnumpy(), scales.transpose(1, 0, 2))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize("shape", [(64,), (64, 63)])
def test_dual_axis_invalid_shape(shape):
    """
    Feature: Dual-axis input validation.
    Description: Pass a vector or an odd FP4 width.
    Expectation: Reject inputs that cannot produce two packed outputs.
    """
    with pytest.raises(RuntimeError):
        npu_dynamic_mx_quant_with_dual_axis(Tensor(np.ones(shape, np.float16)))
        ms.runtime.synchronize()
