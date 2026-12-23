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
"""Public PyNative empty_strided contract tests; never compare uninitialized data."""
import numpy as np
import pytest
import mindspore as ms
from mindspore import mint
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1)
@pytest.mark.parametrize('size,stride', [((2, 3), (3, 1)), ((2, 3), (1, 2)),
                                      ((2, 3), (7, 2)), ((2, 3), (0, 1)),
                                      ((2, 1, 5, 4), (2, 4, 3, 7)),
                                      ((), ()), ((0, 3), (999, 2))])
@pytest.mark.parametrize('dtype', [ms.float16, ms.bfloat16, ms.float32, ms.float64,
                                 ms.int8, ms.int16, ms.int32, ms.int64, ms.uint8,
                                 ms.bool_, ms.complex64, ms.complex128])
def test_empty_strided_layout(size, stride, dtype):
    """
    Feature: mint.empty_strided.
    Description: Check physical strided allocation and initialized values.
    Expectation: Shape, dtype, stride and values after a uniform fill match.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    output = mint.empty_strided(size, stride, dtype=dtype, device='npu')
    assert output.shape == size
    assert tuple(output.stride()) == stride
    assert output.dtype == dtype
    assert output.storage_offset() == 0
    # Initialize the zero-stride case through its non-overlapping first row.
    # Operations writing overlapping elements have undefined upstream semantics.
    target = output[0] if stride == (0, 1) else output
    target.fill_(1)
    ms.runtime.synchronize()
    actual = output.asnumpy()
    if dtype == ms.bfloat16:
        actual = actual.astype(np.float32)
    np.testing.assert_array_equal(actual, np.ones(size))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1)
@pytest.mark.parametrize('device', [None, 'Ascend', 'npu', 'CPU', 'cpu', 'meta'])
def test_empty_strided_device(device):
    """
    Feature: mint.empty_strided.
    Description: Exercise default and explicit device selection.
    Expectation: A factory result retains the requested device and layout.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    output = mint.empty_strided(size=[2, 3], stride=[1, 2], dtype=None, device=device)
    assert output.shape == (2, 3)
    assert output.dtype == ms.float32
    assert tuple(output.stride()) == (1, 2)
    if device is not None:
        assert output.device.split(':')[0].lower() == ('ascend' if device == 'npu' else device.lower())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1)
@pytest.mark.parametrize('size,stride', [((-1, 3), (3, 1)), ((2, 3), (-3, 1)),
                                      ((2, 3), (1,)), ((2,), (2**62,)),
                                      ((2**32, 2**32), (0, 0))])
def test_empty_strided_invalid(size, stride):
    """
    Feature: mint.empty_strided.
    Description: Reject invalid layouts and storage overflow before allocation.
    Expectation: A clear value error is raised without submitting a kernel.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    with pytest.raises(ValueError):
        mint.empty_strided(size, stride)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1)
@pytest.mark.parametrize('pin_memory', [False, None, True])
def test_empty_strided_pin_memory(pin_memory):
    """
    Feature: mint.empty_strided.
    Description: Preserve explicit None and real CPU pinned allocation.
    Expectation: CPU memory is pinned only for True; NPU rejects True.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    output = mint.empty_strided((2, 3), (7, 2), device='cpu', pin_memory=pin_memory)
    assert output.is_pinned() == (pin_memory is True)
    assert tuple(output.stride()) == (7, 2)
    output.fill_(1)
    ms.runtime.synchronize()
    np.testing.assert_array_equal(output.asnumpy(), np.ones((2, 3)))
    if pin_memory is True:
        with pytest.raises(RuntimeError):
            mint.empty_strided((2, 3), (3, 1), device='npu', pin_memory=True)
            ms.runtime.synchronize()
    else:
        assert mint.empty_strided((2, 3), (3, 1), pin_memory=pin_memory).shape == (2, 3)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1)
@pytest.mark.parametrize('size,stride', [((2, 3), (3, 1)), ((), ()), ((0, 3), (3, 1))])
def test_empty_strided_invalid_dtype(size, stride):
    """
    Feature: mint.empty_strided.
    Description: Non-numeric types must not enter storage-byte arithmetic.
    Expectation: Both empty and nonempty outputs reject string dtype safely.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    with pytest.raises(TypeError):
        mint.empty_strided(size, stride, dtype=ms.common.dtype.string)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1)
@pytest.mark.parametrize('dtype', [ms.uint16, ms.uint32, ms.uint64, ms.float8_e4m3fn,
                                 ms.float8_e5m2, ms.float8_e8m0fnu])
def test_empty_strided_extended_dtype(dtype):
    """
    Feature: mint.empty_strided.
    Description: Allocation-only dtypes retain their type and strided metadata.
    Expectation: Shape, dtype, stride and device are correct without reading uninitialized values.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    output = mint.empty_strided((2, 3), (7, 2), dtype=dtype, device='npu')
    ms.runtime.synchronize()
    assert output.shape == (2, 3)
    assert tuple(output.stride()) == (7, 2)
    assert output.dtype == dtype
    assert output.device.split(':')[0] == 'Ascend'


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1)
@pytest.mark.parametrize('device', ['npu', 'CPU'])
@pytest.mark.parametrize('dtype', [ms.float32, ms.int32])
def test_empty_strided_write_offsets(device, dtype):
    """
    Feature: mint.empty_strided.
    Description: Distinct writes exercise noncontiguous storage offsets and CPU synchronization.
    Expectation: Each logical index reads its initialized value on both devices.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    output = mint.empty_strided((2, 3), (5, 1), dtype=dtype, device=device)
    output.fill_(0)
    output[0, 0] = 3
    output[1, 2] = 7
    ms.runtime.synchronize()
    np.testing.assert_array_equal(output.asnumpy(), np.array([[3, 0, 0], [0, 0, 7]]))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1)
def test_empty_strided_pin_memory_type():
    """
    Feature: mint.empty_strided.
    Description: Nullable bool keeps the original strict bool domain.
    Expectation: An integer is rejected rather than converted to True.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    with pytest.raises(TypeError):
        mint.empty_strided((2, 3), (3, 1), pin_memory=1)
        ms.runtime.synchronize()
