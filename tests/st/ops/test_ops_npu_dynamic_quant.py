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
"""PyNative tests for the public NPU dynamic quantization interface."""
import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint
from mindspore._c_expression import MSContext
from mindspore.mint.npu import npu_dynamic_quant
from tests.mark_utils import arg_mark


@pytest.fixture(autouse=True)
def pynative_context():
    """Run the public API in eager mode."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")


def require_950():
    """Check the SoC only for the modes specific to Ascend 950."""
    if "950" not in MSContext.get_instance().get_ascend_soc_version().lower():
        pytest.skip("This quantization mode requires Ascend 950.")


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("dtype", [ms.float16, ms.bfloat16])
@pytest.mark.parametrize("grouped", [False, True])
def test_npu_dynamic_quant(dtype, grouped):
    """
    Feature: mint.npu.npu_dynamic_quant.
    Description: Quantize tokens with and without group-specific smoothing.
    Expectation: Both the quantized values and the per-token scales agree with the reference.
    """
    assert npu_dynamic_quant is mint.npu.npu_dynamic_quant
    assert "npu_dynamic_quant" in mint.npu.__all__
    values = np.tile(np.arange(-127, 129, dtype=np.float32).clip(-127, 127), (32, 1))
    x = Tensor(values, dtype)
    if grouped:
        smooth = np.stack([np.ones(256), np.full(256, 2.0)]).astype(np.float32)
        y, scale = npu_dynamic_quant(input=x, smooth_scales=Tensor(smooth, dtype),
                                     group_index=Tensor([8, 32], ms.int32), dst_type=ms.int8)
        values[8:] *= 2
    else:
        y, scale = npu_dynamic_quant(x)
    reference = np.max(np.abs(values), axis=-1) / 127
    assert y.dtype == ms.int8 and scale.dtype == ms.float32
    np.testing.assert_array_equal(y.asnumpy(), np.rint(values / reference[:, None]).astype(np.int8))
    np.testing.assert_allclose(scale.asnumpy(), reference, rtol=1e-5)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("dst_type", [ms.dtype.qint4x2, 16])
def test_npu_dynamic_quant_packed(dst_type):
    """
    Feature: Packed symmetric int4 quantization.
    Description: Quantize signed values with a known scale and inspect every packed nibble.
    Expectation: The last dimension is packed into int32 words in increasing nibble order.
    """
    values = np.tile(np.array([-7, -4, -2, -1, 0, 1, 3, 7], dtype=np.float16), (16, 32))
    y, scale = npu_dynamic_quant(Tensor(values), dst_type=dst_type)
    assert y.shape == (16, 32) and y.dtype == ms.int32
    nibbles = (y.asnumpy()[..., None] >> (4 * np.arange(8))) & 15
    np.testing.assert_array_equal(np.where(nibbles < 8, nibbles, nibbles - 16).reshape(values.shape), values)
    np.testing.assert_allclose(scale.asnumpy(), np.ones(16), rtol=1e-5)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("mode", ["perchannel", "pertensor"])
def test_npu_dynamic_quant_modes(mode):
    """
    Feature: Ascend 950 quantization modes.
    Description: Compare per-channel smoothing and full-tensor scaling against a float32 reduction.
    Expectation: The output values and the scale reduction axes match the requested mode.
    """
    require_950()
    values = np.tile(np.arange(1, 33, dtype=np.float32)[:, None], (2, 1, 256))
    smooth = Tensor(np.full(32, 2.0), ms.bfloat16) if mode == "perchannel" else None
    y, scale = npu_dynamic_quant(Tensor(values, ms.bfloat16), smooth_scales=smooth, quant_mode=mode)
    if mode == "perchannel":
        values *= 2
    reference = np.amax(values, axis=-2 if mode == "perchannel" else None, keepdims=True) / 127
    expected_scale = reference.squeeze(-2) if mode == "perchannel" else reference.reshape(1)
    assert y.dtype == ms.int8 and scale.dtype == ms.float32
    assert scale.shape == expected_scale.shape
    np.testing.assert_allclose(scale.asnumpy(), expected_scale, rtol=1e-5)
    np.testing.assert_allclose(y.asnumpy(), np.rint(values / reference), atol=1, rtol=0)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("shape, dst_type", [((256,), ms.int8), ((32, 255), ms.dtype.qint4x2)])
def test_npu_dynamic_quant_invalid_shape(shape, dst_type):
    """
    Feature: Dynamic quantization input constraints.
    Description: Supply a vector or a last dimension that does not fit packed int4 words.
    Expectation: Reject the shape before dispatch.
    """
    with pytest.raises(RuntimeError):
        npu_dynamic_quant(Tensor(np.ones(shape, dtype=np.float16)), dst_type=dst_type)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("code", [258, [1.0], 1])
def test_npu_dynamic_quant_scalar_arguments(code):
    """
    Feature: Upstream scalar and tensor argument conversions.
    Description: Pass an extended int8 code or a single-element tensor and a tensor maximum.
    Expectation: The quantized values and scales match int8 quantization.
    """
    values = np.full((32, 256), 127.0, dtype=np.float16)
    dst = code if code == 258 else Tensor(code)
    y, scale = npu_dynamic_quant(Tensor(values), dst_type=dst, dst_type_max=Tensor([0.0]))
    assert y.dtype == ms.int8
    np.testing.assert_array_equal(y.asnumpy(), values)
    np.testing.assert_allclose(scale.asnumpy(), np.ones(32), rtol=1e-5)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("key", ["dst_type", "dst_type_max"])
def test_npu_dynamic_quant_invalid_scalar(key):
    """
    Feature: Scalar arguments to dynamic quantization.
    Description: Supply a two-element tensor where a single number is required.
    Expectation: Reject ambiguous scalar conversion.
    """
    with pytest.raises(ValueError, match="Only one element"):
        npu_dynamic_quant(Tensor(np.ones((32, 256), dtype=np.float16)), **{key: Tensor([1, 1])})


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("code, dtype, limit", [
    (290, ms.uint8, 16384), (291, ms.dtype.float8_e5m2, 57344), (292, ms.dtype.float8_e4m3fn, 448)])
def test_npu_dynamic_quant_float8(code, dtype, limit):
    """
    Feature: Ascend 950 floating-point quantization.
    Description: Quantize signed unit values and zeros with a custom HiFloat8 or default FP8 limit.
    Expectation: Both the encoded values and per-token scales match the upstream result.
    """
    require_950()
    values = np.tile(np.array([-1, 0, -1, 1], dtype=np.float16), (32, 64))
    maximum = float(limit) if code == 290 else 0.0
    y, scale = npu_dynamic_quant(Tensor(values), dst_type=code, dst_type_max=maximum)
    assert y.dtype == dtype and scale.dtype == ms.float32
    np.testing.assert_allclose(scale.asnumpy(), np.full(32, 1 / limit), rtol=1e-5)
    if code == 290:
        np.testing.assert_array_equal(y.asnumpy(), np.tile([236, 0, 236, 108], (32, 64)))
    else:
        np.testing.assert_array_equal(y.astype(ms.float32).asnumpy(), values.astype(np.float32) * limit)
