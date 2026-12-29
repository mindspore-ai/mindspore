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
from mindspore.mint.npu import _npu_swiglu_backward_mx_quant_with_dual_axis
from tests.mark_utils import arg_mark


def _select_runtime():
    """Select the PyNative runtime and check the kernel's hardware requirement."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    if '950' not in ms.hal.get_device_name(ms.get_context('device_id'), 'Ascend'):
        pytest.skip('Dual-axis SwiGLU MX quantization requires Ascend 950.')


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_swiglu_backward_mx_quant_with_dual_axis_exports():
    """
    Feature: Public SwiGLU MX quantization API.
    Description: Verify both exports and the keyword-only argument boundary.
    Expectation: The exports are identical and options are keyword-only.
    """
    api_name = '_npu_swiglu_backward_mx_quant_with_dual_axis'
    assert api_name in mint.npu.__all__
    assert getattr(mint.npu, api_name) is _npu_swiglu_backward_mx_quant_with_dual_axis
    assert not hasattr(mint.npu, 'npu_swiglu_backward_mx_quant_with_dual_axis')
    parameters = inspect.signature(_npu_swiglu_backward_mx_quant_with_dual_axis).parameters
    assert parameters['group_index'].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters['dst_type'].default == 24


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_swiglu_backward_mx_quant_with_dual_axis_defaults():
    """
    Feature: Default E4M3 quantization.
    Description: Check the two independently quantized tensors and all scale pairs for unit inputs.
    Expectation: Both axes reproduce the expected FP8 values and E8M0 bytes exactly.
    """
    _select_runtime()
    x = Tensor(np.ones((4, 128)), ms.bfloat16)
    y_grad = Tensor(np.ones((4, 64)), ms.bfloat16)
    outputs = _npu_swiglu_backward_mx_quant_with_dual_axis(x, y_grad)
    assert isinstance(outputs, tuple) and len(outputs) == 4
    y1, scale1, y2, scale2 = outputs
    assert y1.dtype == y2.dtype == ms.float8_e4m3fn
    assert scale1.dtype == scale2.dtype == ms.uint8
    assert y1.shape == y2.shape == (4, 128)
    # For x=dy=1 the two gradients are about 0.928 and 0.731.
    # E8M0 bytes 119 and 118 encode 2**-8 and 2**-9 respectively.
    expected = np.tile(np.repeat([240, 384], 64), (4, 1))
    expected_last = np.tile([[119, 119], [118, 118]], (4, 1, 1))
    expected_rows = np.repeat([[[119, 0], [118, 0]]], 64, axis=1)
    for value in (y1, y2):
        np.testing.assert_array_equal(value.astype(ms.float32).asnumpy(), expected)
    np.testing.assert_array_equal(scale1.asnumpy(), expected_last)
    np.testing.assert_array_equal(scale2.asnumpy(), expected_rows)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize("dtype", [ms.float16, ms.bfloat16])
@pytest.mark.parametrize('destination', [292, ms.float8_e4m3fn])
def test_npu_swiglu_backward_mx_quant_with_dual_axis_grouped(dtype, destination):
    """
    Feature: Grouped row scales.
    Description: Two groups occupy an exact multiple of 64 rows.
    Expectation: The row scale shape includes the two additional group slots.
    """
    _select_runtime()
    x = Tensor(np.ones((64, 128)), dtype)
    y_grad = Tensor(np.ones((64, 64)), dtype)
    group_index = Tensor([32, 64], ms.int64)
    y1, scale1, y2, scale2 = _npu_swiglu_backward_mx_quant_with_dual_axis(
        x=x, y_grad=y_grad, group_index=group_index, dst_type=destination, dst_type_max=0)
    assert y1.shape == y2.shape == (64, 128)
    assert y1.dtype == y2.dtype == ms.float8_e4m3fn
    assert scale1.shape == (64, 2, 2)
    assert scale2.shape == (3, 128, 2)
    assert scale1.dtype == scale2.dtype == ms.uint8
    np.testing.assert_array_equal(y1.astype(ms.float32).asnumpy(), y2.astype(ms.float32).asnumpy())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize("first, stop", [(2, 4), (3, 128)])
def test_swiglu_mx_grad_group_boundary(first, stop):
    """
    Feature: Valid rows in partially and fully grouped gradients.
    Description: Increase the upstream gradient fourfold after a non-aligned group boundary.
    Expectation: Both directions preserve normalized FP8 values and use independent group exponents.
    """
    _select_runtime()
    x = Tensor(np.ones((128, 128)), ms.bfloat16)
    grad = np.ones((128, 64), np.float32)
    grad[first:stop] = 4
    groups = Tensor([first, stop], ms.int64)
    y1, scale1, y2, scale2 = _npu_swiglu_backward_mx_quant_with_dual_axis(
        x, Tensor(grad, ms.bfloat16), group_index=groups)
    assert y1.shape == y2.shape == (128, 128)
    assert scale1.shape == (128, 2, 2)
    assert scale2.shape == (4, 128, 2)
    # In E4M3, 240 and 384 have byte values 119 and 124. Ignore uncovered rows.
    expected = np.tile(np.repeat([119, 124], 64), (stop, 1))
    for output in (y1, y2):
        np.testing.assert_array_equal(output.view(ms.uint8).asnumpy()[:stop], expected)
    expected_last = np.tile([[119, 119], [118, 118]], (stop, 1, 1))
    expected_last[first:] += 2
    np.testing.assert_array_equal(scale1.asnumpy()[:stop], expected_last)
    # Only compare scales for occupied 32-row blocks. Each group starts a new pair.
    rows = scale2.asnumpy()
    exponents = np.repeat([119, 118], 64)
    np.testing.assert_array_equal(rows[0, :, 0], exponents)
    for block in range((stop - first + 31) // 32):
        np.testing.assert_array_equal(rows[1 + block // 2, :, block % 2], exponents + 2)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_swiglu_backward_mx_quant_with_dual_axis_batch():
    """
    Feature: Batched gradient quantization.
    Description: The explicit upstream gradient has half the width of x.
    Expectation: Both quantized gradients have the full input width and preserve the batch dimensions.
    """
    _select_runtime()
    x = Tensor(np.ones((2, 4, 128)), ms.float16)
    y_grad = Tensor(np.ones((2, 4, 64)), ms.float16)
    outputs = _npu_swiglu_backward_mx_quant_with_dual_axis(x, y_grad, group_index=None)
    assert [t.shape for t in outputs] == [(2, 4, 128), (2, 4, 2, 2), (2, 4, 128), (2, 1, 128, 2)]
    ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize("shape", [(64,), (4, 10), (4, 0)])
def test_npu_swiglu_backward_mx_quant_with_dual_axis_invalid_shape(shape):
    """
    Feature: Input shape validation.
    Description: Reject an invalid rank or trailing width.
    Expectation: Raise RuntimeError before invoking the kernel.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor(np.ones(shape), ms.bfloat16)
    y_grad = Tensor(np.ones((*shape[:-1], shape[-1] // 2)), ms.bfloat16)
    with pytest.raises(RuntimeError):
        _npu_swiglu_backward_mx_quant_with_dual_axis(x, y_grad)
        ms.runtime.synchronize()
