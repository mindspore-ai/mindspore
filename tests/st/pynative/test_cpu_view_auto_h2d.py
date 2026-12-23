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
"""Implicit H2D must copy logical CPU view elements, including offsets and holes."""
import numpy as np
import pytest
import mindspore as ms
from mindspore import mint
from mindspore.ops.auto_generate import as_strided
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1)
@pytest.mark.parametrize('dtype,np_dtype', [(ms.float32, np.float32), (ms.int32, np.int32)])
@pytest.mark.parametrize('layout', ['transpose', 'holes', 'offset', 'narrow', 'empty'])
def test_cpu_view_auto_h2d(dtype, np_dtype, layout):
    """
    Feature: PyNative implicit H2D for CPU views.
    Description: Transfer transposed, strided, offset and empty CPU views under an Ascend context.
    Expectation: The Ascend operator observes exactly the logical host values and shape.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device('CPU')
    values = np.arange(12, dtype=np_dtype).reshape(3, 4)
    tensor = ms.Tensor(values, dtype=dtype)
    if layout == 'transpose':
        view = tensor.transpose(1, 0)
        expected = values.transpose(1, 0)
    elif layout == 'holes':
        view = tensor[:, ::2]
        expected = values[:, ::2]
    elif layout == 'offset':
        view = tensor[1:]
        expected = values[1:]
    elif layout == 'narrow':
        view = tensor[:, 1:3]
        expected = values[:, 1:3]
    else:
        view = tensor[:0]
        expected = values[:0]
    assert view.device == 'CPU'
    ms.set_device('Ascend', 0)
    output = mint.add(view, 1)
    ms.runtime.synchronize()
    assert output.device.split(':')[0] == 'Ascend'
    np.testing.assert_array_equal(output.asnumpy(), expected + 1)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1)
@pytest.mark.parametrize('dtype,np_dtype', [(ms.float32, np.float32), (ms.int32, np.int32)])
@pytest.mark.parametrize('layout', ['holes', 'dense'])
def test_cpu_view_inplace_auto_h2d(dtype, np_dtype, layout):
    """
    Feature: Implicit H2D for a CPU view used by an in-place operator.
    Description: Gather a CPU view without replacing its Tensor identity before implicit migration.
    Expectation: The migrated Ascend tensor receives fill and index writes; other CPU aliases stay unchanged.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device('CPU')
    stride = (5, 1) if layout == 'holes' else (3, 1)
    size = 8 if layout == 'holes' else 6
    base = ms.Tensor(np.zeros(size, dtype=np_dtype), dtype=dtype)
    view = as_strided(base, (2, 3), stride, 0)
    assert view.device == 'CPU'
    assert tuple(view.stride()) == stride
    ms.set_device('Ascend', 0)
    view.fill_(5)
    ms.runtime.synchronize()
    # Match the existing dense CPU implicit-migration contract: the input object
    # becomes dense Ascend storage, while other CPU aliases retain their storage.
    assert view.device.split(':')[0] == 'Ascend'
    assert tuple(view.stride()) == (3, 1)
    assert base.device == 'CPU'
    np.testing.assert_array_equal(base.asnumpy(), np.zeros(size))
    np.testing.assert_array_equal(view.asnumpy(), np.full((2, 3), 5))
    view[0, 0] = 3
    view[1, 2] = 7
    ms.runtime.synchronize()
    np.testing.assert_array_equal(view.asnumpy(), np.array([[3, 5, 5], [5, 5, 7]]))
