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
"""Public PyNative tests for mint.npu.npu_dynamic_mx_quant."""
import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint
from mindspore._c_expression import MSContext
from mindspore.mint.npu import npu_dynamic_mx_quant
from tests.mark_utils import arg_mark


@pytest.fixture(autouse=True)
def _setup_device():
    """Use the supported NPU family for the MX kernels."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
    if "ascend950" not in MSContext.get_instance().get_ascend_soc_version().lower():
        pytest.skip("MX quantization requires Ascend 950.")


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize("dtype", [ms.float16, ms.bfloat16, ms.float32])
@pytest.mark.parametrize("dst, output_type, code, exponent", [
    (23, ms.float8_e5m2, 120, 112),
    (ms.float8_e4m3fn, ms.float8_e4m3fn, 120, 119),
    (296, ms.uint8, 102, 125),
    (297, ms.uint8, 68, 127),
])
def test_single_axis_quantized_units(dtype, dst, output_type, code, exponent):
    """
    Feature: MX quantization on Ascend.
    Description: Check encodings of unit blocks in all four destination formats.
    Expectation: The quantized value is the reciprocal of the E8M0 scale.
    """
    x = Tensor(np.ones((64, 128)), dtype)
    y, scale = npu_dynamic_mx_quant(input=x, dst_type=dst, scale_alg=None)
    width = 64 if output_type == ms.uint8 else 128
    assert y.shape == (64, width)
    assert y.dtype == output_type
    np.testing.assert_array_equal(y.view(ms.uint8).asnumpy(), code)
    assert scale.shape == (64, 2, 2)
    assert scale.dtype == ms.uint8
    np.testing.assert_array_equal(scale.asnumpy(), exponent)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_single_axis_defaults_and_block_size():
    """
    Feature: Axis selection and block sizes in MX quantization.
    Description: Quantize two row blocks of different magnitudes with the default and explicit axes.
    Expectation: Scale pairs follow the quantization axis and FP4 packing always halves the width.
    """
    assert mint.npu.npu_dynamic_mx_quant is npu_dynamic_mx_quant
    assert "npu_dynamic_mx_quant" in mint.npu.__all__
    values = np.ones((128, 64), np.float16)
    values[64:] = 4
    x = Tensor(values)
    y, scale = mint.npu.npu_dynamic_mx_quant(x)
    assert y.shape == (128, 32)
    np.testing.assert_array_equal(y.asnumpy(), 102)
    expected = np.full((128, 1, 2), 125, np.uint8)
    expected[64:] = 127
    np.testing.assert_array_equal(scale.asnumpy(), expected)
    for axis in (-2, 0):
        y, scale = npu_dynamic_mx_quant(x, axis=axis, block_size=64, dst_type=23)
        assert y.shape == (128, 64)
        np.testing.assert_array_equal(y.view(ms.uint8).asnumpy(), 120)
        np.testing.assert_array_equal(scale.asnumpy(), np.tile([112, 114], (1, 64, 1)))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize("axis, block", [(-3, 32), (2, 32), (-1, 0), (-1, 48), (-1, 1056)])
def test_single_axis_invalid_parameters(axis, block):
    """
    Feature: MX quantization input validation.
    Description: Exercise out-of-range axes and invalid block sizes.
    Expectation: Invalid calls fail before launching a quantization kernel.
    """
    with pytest.raises(RuntimeError):
        npu_dynamic_mx_quant(Tensor(np.ones((64, 64), np.float16)), axis=axis, block_size=block)
        ms.runtime.synchronize()
