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
"""Own Ascend foreach copy contract, real devices and unsupported derivative."""
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, mint
from mindspore.mint import _foreach_copy_
from tests.mark_utils import arg_mark


def device_tensor(values, dtype=ms.float32):
    """Allocate the actual Ascend operand rather than infer its device from context."""
    return Tensor(values, dtype=dtype, device='CPU').move_to('Ascend')


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.bfloat16, ms.int32, ms.int64, ms.float64, ms.bool_])
@pytest.mark.parametrize('count', [1, 48, 49])
def test_foreach_copy_chunks(dtype, count):
    """
    Feature: mint._foreach_copy_.
    Description: Copy seven supported dtypes across48-element chunk boundaries on actual Ascend tensors.
    Expectation: Every destination preserves dtype and alias, and receives its paired source values.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    sources = [device_tensor([i + 1, i + 2], dtype) for i in range(count)]
    values = [device_tensor([0, 0], dtype) for _ in range(count)]
    original = list(values)
    assert _foreach_copy_(values, sources) is values
    for target, source, before in zip(values, sources, original):
        assert target is before and target.dtype == dtype
        np.testing.assert_array_equal(target.asnumpy(), source.asnumpy())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('source_dtype,target_dtype', [(ms.float32, ms.float16), (ms.float32, ms.bfloat16),
                                                      (ms.float16, ms.float32), (ms.bfloat16, ms.float32),
                                                      (ms.int32, ms.float32)])
def test_foreach_copy_dtype(source_dtype, target_dtype):
    """
    Feature: Foreach copy dtype conversion.
    Description: Exercise each supported crossfloat pair and the integral slow copy route.
    Expectation: The existing destination dtype is retained and all copied integer values remain exact.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    sources = [device_tensor([1, 2, 3], source_dtype)]
    values = [device_tensor([0, 0, 0], target_dtype)]
    _foreach_copy_(values, sources)
    assert values[0].dtype == target_dtype
    np.testing.assert_array_equal(values[0].float().asnumpy(), [1, 2, 3])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
def test_foreach_copy_groups_views_broadcast():
    """
    Feature: Foreach copy source-dtype groups and fallback.
    Description: Copy heterogeneous float pairs, strided source/destination views and broadcast inputs.
    Expectation: Grouped destinations and logical view regions match, and untouched base regions stay zero.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    sources = [device_tensor([1., 2.]), device_tensor([3., 4.], ms.float16)]
    values = [device_tensor([0., 0.], ms.float16), device_tensor([0., 0.])]
    _foreach_copy_(values, sources)
    for value, expected in zip(values, ([1., 2.], [3., 4.])):
        np.testing.assert_allclose(value.asnumpy(), expected)
    source = device_tensor(np.arange(1., 25., dtype=np.float32).reshape(4, 6))
    base = device_tensor(np.zeros((4, 8), np.float32))
    target = [base[:, :3], device_tensor(np.zeros((4, 3), np.float32)),
              device_tensor(np.zeros((4, 3), np.float32))]
    _foreach_copy_(target, [source[:, ::2], source[0, :3], device_tensor(2.)])
    for value, expected in zip(target, (np.arange(1., 25.).reshape(4, 6)[:, ::2],
                                       np.tile([1., 2., 3.], (4, 1)), np.full((4, 3), 2.))):
        np.testing.assert_allclose(value.asnumpy(), expected)
    np.testing.assert_array_equal(base.asnumpy()[:, 3:], 0.)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('container', [list, tuple])
def test_foreach_copy_alias_versions_cache(container):
    """
    Feature: Foreach copy aliases, versions and cached addresses.
    Description: Repeat with changing source allocations and values, preserving original container and all versions.
    Expectation: All three destination versions increment once per call and every source is refreshed.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = container(device_tensor([0., 0.]) for _ in range(3))
    versions = [getattr(value, '_version') for value in values]
    for step in range(3):
        sources = container(device_tensor([step + i + 1., step + i + 2.]) for i in range(3))
        assert _foreach_copy_(self=values, src=sources, non_blocking=False) is values
        ms.runtime.synchronize()
        for index, value in enumerate(values):
            assert getattr(value, '_version') == versions[index] + step + 1
            np.testing.assert_allclose(value.asnumpy(), [step + index + 1., step + index + 2.])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('to_device', [False, True])
@pytest.mark.parametrize('non_blocking', [False, True])
def test_foreach_copy_host_device(to_device, non_blocking):
    """
    Feature: Foreach copy host/device batch ABI.
    Description: Submit both host/device directions with blocking and nonblocking control.
    Expectation: Destination device and original buffers are retained, with all values ready after explicit sync.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    sources = [Tensor([1., 2.], device='CPU'), Tensor([3., 4., 5.], device='CPU')]
    values = [Tensor([0., 0.], device='CPU'), Tensor([0., 0., 0.], device='CPU')]
    if to_device:
        values = [value.move_to('Ascend') for value in values]
    else:
        sources = [value.move_to('Ascend') for value in sources]
    devices = [str(value.device) for value in values]
    assert _foreach_copy_(values, sources, non_blocking) is values
    ms.runtime.synchronize()
    assert [str(value.device) for value in values] == devices
    for value, expected in zip(values, ([1., 2.], [3., 4., 5.])):
        np.testing.assert_allclose(value.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
def test_foreach_copy_strided_host_transfer():
    """
    Feature: Foreach copy noncontiguous host fallback.
    Description: Copy strided NPU views with contiguous CPU buffers in both host/device directions.
    Expectation: Only addressed positions in the original destination base are changed.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    for to_device in (False, True):
        host = Tensor([1., 3.] if to_device else [0., 0.], device='CPU')
        base = device_tensor([0., 0., 0., 0.] if to_device else [1., 2., 3., 4.])
        view = base[::2]
        target, source = (view, host) if to_device else (host, view)
        assert str(host.device) == 'CPU'
        assert str(base.device).startswith('Ascend') and str(view.device).startswith('Ascend')
        assert tuple(view.stride()) == (2,)
        _foreach_copy_([target], [source])
        ms.runtime.synchronize()
        assert str(host.device) == 'CPU' and str(view.device).startswith('Ascend')
        np.testing.assert_allclose(base.asnumpy() if to_device else host.asnumpy(),
                                   [1., 0., 3., 0.] if to_device else [1., 3.])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
def test_foreach_copy_invalid_and_backward():
    """
    Feature: Foreach copy signature and derivative contract.
    Description: Supply empty/mismatched lists, None nonblocking, then differentiate a copied source.
    Expectation: Invalid calls reject and a valid forward has the explicit unsupported foreach derivative.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    value = device_tensor([1., 2.])
    for args in (([], []), ([value], [])):
        with pytest.raises(RuntimeError):
            _foreach_copy_(*args)
            ms.runtime.synchronize()
    with pytest.raises(TypeError):
        _foreach_copy_([value], [value], non_blocking=None)
        ms.runtime.synchronize()

    def function(source):
        values = [mint.zeros_like(source)]
        return _foreach_copy_(values, [source])[0].sum()

    with pytest.raises(RuntimeError, match='derivative.*not implemented'):
        ms.grad(function)(value)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('dtype', [ms.float8_e4m3fn, ms.float8_e5m2])
@pytest.mark.parametrize('to_device', [False, True])
@pytest.mark.parametrize('non_blocking', [False, True])
def test_foreach_copy_low_dtype_host_fallback(dtype, to_device, non_blocking):
    """
    Feature: Foreach copy declared CPU dtype fallback restriction.
    Description: Submit cross-dtype copies with contiguous CPU buffers and strided NPU views for both float8 formats.
    Expectation: Value inference rejects before the destination is modified.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    host = Tensor(np.array([1., 3.], np.float32), dtype=dtype, device='CPU')
    device = device_tensor([0., 0., 0., 0.])
    if to_device:
        destination, source = device[::2], host
    else:
        destination, source = host, device[::2]
    expected_devices = (str(destination.device), str(source.device))
    assert str(host.device) == 'CPU' and str(device.device).startswith('Ascend')
    destination_base = device if to_device else host
    before = destination_base.get_bytes()
    assert (str(destination.device), str(source.device)) == expected_devices
    with pytest.raises(TypeError, match='CPU dtype fallback is not implemented'):
        _foreach_copy_([destination], [source], non_blocking=non_blocking)
        ms.runtime.synchronize()
    assert (str(destination.device), str(source.device)) == expected_devices
    assert destination_base.get_bytes() == before
    np.testing.assert_array_equal(device.asnumpy(), [0., 0., 0., 0.])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.bfloat16])
def test_foreach_copy_contiguous_cpu_buffers(dtype):
    """
    Feature: Foreach copy host-only pair in the Ascend entry.
    Description: Preserve contiguous CPU buffer addresses and copy three ordinary floating dtypes.
    Expectation: The original CPU destination contains paired source bytes without a slice metadata requirement.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    source = Tensor(np.array([3., 4.], np.float32), dtype=dtype, device='CPU')
    destination = Tensor(np.array([1., 2.], np.float32), dtype=dtype, device='CPU')
    values = [destination]
    assert _foreach_copy_(values, [source]) is values
    ms.runtime.synchronize()
    assert str(source.device) == 'CPU' and str(destination.device) == 'CPU'
    assert destination.get_bytes() == source.get_bytes()
