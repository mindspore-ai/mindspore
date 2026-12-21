# Copyright 2024 Huawei Technologies Co., Ltd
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
# pylint: disable=unused-variable
"""Public AsStrided view, storage bounds and differentiation contracts."""
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, mint, ops
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.bool_, ms.uint8, ms.int8, ms.int16, ms.int32, ms.int64,
                                 ms.float16, ms.bfloat16, ms.float32, ms.float64,
                                 ms.complex64, ms.complex128])
def test_as_strided_view(dtype):
    """
    Feature: mint.as_strided.
    Description: Check native views preserve geometry, dtype and storage aliasing.
    Expectation: Values and writes match the base storage.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.arange(12, dtype=np.float32)
    x = Tensor(values, dtype=dtype)
    view = mint.as_strided(input=x, size=[2, 2], stride=[1, 3], storage_offset=2)
    expected = values[[[2, 5], [3, 6]]]
    if dtype == ms.bool_:
        expected = expected.astype(bool)
    np.testing.assert_array_equal(view.asnumpy(), expected)
    assert view.dtype == dtype
    assert tuple(view.stride()) == (1, 3)
    assert view.storage_offset() == 2
    view[0, 0] = 0
    base_values = x.astype(ms.float32).asnumpy() if dtype == ms.bfloat16 else x.asnumpy()
    assert base_values[2] == 0


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_as_strided_offset_and_empty():
    """
    Feature: mint.as_strided storage offsets.
    Description: Check default inheritance, absolute offsets, scalar and empty views.
    Expectation: Offsets use the base storage and empty views do not access it.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor(np.arange(12, dtype=np.float32))
    v = mint.as_strided(x, (4,), (1,), 3)
    for result in (mint.as_strided(v, (2,), (1,)), mint.as_strided(v, (2,), (1,), None)):
        np.testing.assert_array_equal(result.asnumpy(), [3, 4])
        assert result.storage_offset() == 3
    np.testing.assert_array_equal(mint.as_strided(v, (3,), (1,), 0).asnumpy(), [0, 1, 2])
    assert mint.as_strided(v, (), (), 11).asnumpy() == 11
    empty = mint.as_strided(x, (0, 3), (3, 1), 100)
    assert empty.shape == (0, 3)
    assert empty.storage_offset() == 100


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('size,stride,offset', [((2, 2), (1,), 0), ((-1,), (1,), 0),
                                              ((2,), (-1,), 0), ((2,), (1,), -1),
                                              ((13,), (1,), 0), ((), (), 12),
                                              ((0,), (1,), -1), ((2**62,), (4,), 0), ((2**62, 4), (0, 0), 0),
                                              ((2**62, 4, 0), (0, 0, 0), 0)])
def test_as_strided_invalid_geometry(size, stride, offset):
    """
    Feature: mint.as_strided bounds.
    Description: Reject invalid geometry before creating an unsafe alias.
    Expectation: RuntimeError is raised, including asynchronous errors.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor(np.arange(12, dtype=np.float32))
    ms.runtime.synchronize()
    with pytest.raises(RuntimeError):
        mint.as_strided(x, size, stride, offset)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('stride,counts', [((1, 1), [1, 2, 2, 1, 0, 0]),
                                         ((0, 1), [3, 3, 0, 0, 0, 0])])
def test_as_strided_grad(stride, counts):
    """
    Feature: mint.as_strided overlapping gradients.
    Description: Compare first and second derivatives against storage multiplicities.
    Expectation: Repeated storage indices accumulate their contributions.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor(np.arange(6, dtype=np.float32))

    def loss(value):
        y = mint.as_strided(value, (3, 2), stride)
        return (y * y).sum()

    grad_fn = ops.grad(loss)
    expected = np.array(counts, dtype=np.float32) * 2
    np.testing.assert_array_equal(grad_fn(x).asnumpy(), x.asnumpy() * expected)
    np.testing.assert_array_equal(ops.grad(lambda value: grad_fn(value).sum())(x).asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.complex64, ms.complex128])
def test_as_strided_scalar_component(dtype):
    """
    Feature: mint.as_strided on dtype-reinterpreted storage.
    Description: Real and imaginary scalar views retain both real storage elements.
    Expectation: Bounds use storage bytes in the current dtype's element units.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    z = Tensor(1 + 2j, dtype=dtype)
    for component, expected in ((mint.real(z), 1), (mint.imag(z), 2)):
        assert mint.as_strided(component, (), ()).asnumpy() == expected
        np.testing.assert_array_equal(mint.as_strided(component, (2,), (1,), 0).asnumpy(), [1, 2])
        with pytest.raises(RuntimeError):
            mint.as_strided(component, (), (), 2)
            ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_as_strided_large_metadata():
    """
    Feature: mint.as_strided metadata overflow boundaries.
    Description: Large zero-stride views are valid if their numel fits int64.
    Expectation: Valid metadata is retained without materializing large tensors.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([1.0], dtype=ms.float32)
    assert mint.as_strided(x, (2**32,), (0,)).shape == (2**32,)
    for shape in ((0, 2**62, 4), (2**62, 2, 0), (2**62, 3, 0)):
        assert mint.as_strided(x, shape, (0, 0, 0)).shape == shape


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_as_strided_dispatch_optional_offset():
    """
    Feature: mint.as_strided Python dispatch.
    Description: Round trip optional integer offset through a dispatch callback.
    Expectation: None is retained and callback integer offsets are unpacked correctly.
    """
    from mindspore.utils.ms_dispatch import MsDispatchMode

    class RecordOffset(MsDispatchMode):
        """Record and optionally rewrite offsets while forwarding native dispatch."""
        def __init__(self, replace_none=False):
            self.seen = []
            self.replace_none = replace_none

        def __ms_dispatch__(self, func, args=(), kwargs=None):
            if func.name == "AsStrided":
                self.seen.append(args[-1])
                if self.replace_none and args[-1] is None:
                    args = (*args[:-1], 0)
            return func(*args, **(kwargs or {}))

    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor(np.arange(6, dtype=np.float32))
    view = mint.as_strided(x, (4,), (1,), 2)
    recorder = RecordOffset()
    with recorder:
        inherited = mint.as_strided(view, (2,), (1,))
        explicit = mint.as_strided(view, (2,), (1,), 3)
    assert recorder.seen == [None, 3]
    np.testing.assert_array_equal(inherited.asnumpy(), [2, 3])
    np.testing.assert_array_equal(explicit.asnumpy(), [3, 4])
    with RecordOffset(replace_none=True):
        rewritten = mint.as_strided(view, (2,), (1,))
    np.testing.assert_array_equal(rewritten.asnumpy(), [0, 1])
