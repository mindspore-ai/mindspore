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
"""PyNative tests of the public dual-axis SwiGLU MX quantization API."""
import inspect

import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, mint
from mindspore.mint.npu import npu_swiglu_mx_quant_with_dual_axis
from tests.mark_utils import arg_mark


def _select_runtime():
    """Select the PyNative runtime and check the kernel's hardware requirement."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    if '950' not in ms.hal.get_device_name(ms.get_context('device_id'), 'Ascend'):
        pytest.skip('Dual-axis SwiGLU MX quantization requires Ascend 950.')


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_swiglu_mx_quant_with_dual_axis_exports():
    """
    Feature: Public SwiGLU MX quantization API.
    Description: Verify both exports and the keyword-only argument boundary.
    Expectation: The exports are identical and options are keyword-only.
    """
    assert mint.npu.npu_swiglu_mx_quant_with_dual_axis is npu_swiglu_mx_quant_with_dual_axis
    assert 'npu_swiglu_mx_quant_with_dual_axis' in mint.npu.__all__
    parameters = inspect.signature(npu_swiglu_mx_quant_with_dual_axis).parameters
    assert parameters['group_index'].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters['dst_type'].default == 24


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_swiglu_mx_quant_with_dual_axis_defaults():
    """
    Feature: Default E4M3 quantization.
    Description: Check the two independently quantized tensors and all scale pairs for unit inputs.
    Expectation: Both axes reproduce the expected FP8 values and E8M0 bytes exactly.
    """
    _select_runtime()
    x = Tensor(np.ones((4, 128)), ms.bfloat16)
    outputs = npu_swiglu_mx_quant_with_dual_axis(x)
    assert isinstance(outputs, tuple) and len(outputs) == 4
    y1, scale1, y2, scale2 = outputs
    assert y1.dtype == y2.dtype == ms.float8_e4m3fn
    assert scale1.dtype == scale2.dtype == ms.uint8
    assert y1.shape == y2.shape == (4, 64)
    # SiLU(1) is about 0.731. A scale of 2**-9 (E8M0 byte 118) yields 384 in E4M3.
    expected = np.full((4, 64), 384)
    expected_last = np.full((4, 1, 2), 118)
    expected_rows = np.tile([118, 0], (1, 64, 1))
    for value in (y1, y2):
        np.testing.assert_array_equal(value.astype(ms.float32).asnumpy(), expected)
    np.testing.assert_array_equal(scale1.asnumpy(), expected_last)
    np.testing.assert_array_equal(scale2.asnumpy(), expected_rows)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize("dtype", [ms.float16, ms.bfloat16])
@pytest.mark.parametrize('destination', [292, ms.float8_e4m3fn])
def test_npu_swiglu_mx_quant_with_dual_axis_grouped(dtype, destination):
    """
    Feature: Grouped row scales.
    Description: Two groups occupy an exact multiple of 64 rows.
    Expectation: The row scale shape includes the two additional group slots.
    """
    _select_runtime()
    x = Tensor(np.ones((64, 128)), dtype)
    group_index = Tensor([32, 64], ms.int64)
    y1, scale1, y2, scale2 = npu_swiglu_mx_quant_with_dual_axis(
        x=x, group_index=group_index, dst_type=destination, dst_type_max=0)
    assert y1.shape == y2.shape == (64, 64)
    assert y1.dtype == y2.dtype == ms.float8_e4m3fn
    assert scale1.shape == (64, 1, 2)
    assert scale2.shape == (3, 64, 2)
    assert scale1.dtype == scale2.dtype == ms.uint8
    np.testing.assert_array_equal(y1.astype(ms.float32).asnumpy(), y2.astype(ms.float32).asnumpy())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_swiglu_mx_group_boundary():
    """
    Feature: Independently scaled groups.
    Description: Change the inactive half by a factor of four inside a 32-row block.
    Expectation: The group boundary resets row scaling and the second exponent increases by two.
    """
    _select_runtime()
    values = np.ones((50, 128), np.float16)
    values[17:, 64:] = 4
    groups = Tensor([17, 50], ms.int64)
    y1, scale1, y2, scale2 = npu_swiglu_mx_quant_with_dual_axis(Tensor(values), group_index=groups)
    # Scaling SiLU(1) by four changes the E8M0 exponent but leaves the normalized E4M3 value unchanged.
    for output in (y1, y2):
        np.testing.assert_array_equal(output.astype(ms.float32).asnumpy(), 384)
    expected_last = np.full((50, 1, 2), 118, np.uint8)
    expected_last[17:] = 120
    np.testing.assert_array_equal(scale1.asnumpy(), expected_last)
    expected_rows = np.tile([[[118, 0]], [[120, 120]]], (1, 64, 1))
    np.testing.assert_array_equal(scale2.asnumpy(), expected_rows)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dst_type, packed, scale', [(296, 119, 124), (297, 102, 126)])
def test_npu_swiglu_mx_quant_with_dual_axis_packed(dst_type, packed, scale):
    """
    Feature: Packed FP4 outputs.
    Description: Compute both FP4 formats, with scale algorithm zero.
    Expectation: Only the quantized data is packed. Scale dimensions use the logical width.
    """
    _select_runtime()
    x = Tensor(np.ones((4, 128)), ms.bfloat16)
    outputs = npu_swiglu_mx_quant_with_dual_axis(x, dst_type=dst_type, scale_alg=0)
    assert all(t.dtype == ms.uint8 for t in outputs)
    assert [t.shape for t in outputs] == [(4, 32), (4, 1, 2), (4, 32), (1, 64, 2)]
    np.testing.assert_array_equal(outputs[0].asnumpy(), packed)
    np.testing.assert_array_equal(outputs[2].asnumpy(), packed)
    np.testing.assert_array_equal(outputs[1].asnumpy(), scale)
    np.testing.assert_array_equal(outputs[3].asnumpy(), np.tile([scale, 0], (1, 64, 1)))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dst_type', [23, 291, ms.float8_e5m2])
def test_npu_swiglu_mx_quant_with_dual_axis_right(dst_type):
    """
    Feature: Activation of the right half with E5M2 output.
    Description: Swap asymmetric halves and change the activation side.
    Expectation: The two equivalent calls produce identical outputs, including the final partial row block.
    """
    _select_runtime()
    values = np.arange(65 * 128).reshape(65, 128) % 13 - 6
    x = Tensor(values, ms.float16)
    flipped = Tensor(np.roll(values, 64, axis=-1), ms.float16)
    actual = npu_swiglu_mx_quant_with_dual_axis(x, activate_left=False, dst_type=dst_type)
    reference = npu_swiglu_mx_quant_with_dual_axis(flipped, dst_type=dst_type)
    assert actual[0].dtype == actual[2].dtype == ms.float8_e5m2
    assert actual[3].shape == (2, 64, 2)
    for value, expected in zip(actual, reference):
        np.testing.assert_array_equal(value.astype(ms.float32).asnumpy(), expected.astype(ms.float32).asnumpy())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize("shape", [(64,), (4, 9)])
def test_npu_swiglu_mx_quant_with_dual_axis_invalid_shape(shape):
    """
    Feature: Input shape validation.
    Description: Reject an invalid rank or trailing width.
    Expectation: Raise RuntimeError before invoking the kernel.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor(np.ones(shape), ms.bfloat16)
    with pytest.raises(RuntimeError):
        npu_swiglu_mx_quant_with_dual_axis(x)
        ms.runtime.synchronize()
