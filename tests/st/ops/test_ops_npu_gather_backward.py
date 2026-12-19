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
"""Normal ST for the Ascend gather backward public API."""
import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint

from tests.mark_utils import arg_mark


@pytest.fixture(autouse=True)
def pynative_context():
    """Select the execution mode supported by the public API."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")


def _gather_backward_ref(grad, self_size, dim, index):
    """Reference dense gather backward: zero(self_size).scatter_add(dim, index, grad)."""
    out = np.zeros(self_size, dtype=grad.dtype)
    positions = list(np.indices(grad.shape))
    positions[dim] = index
    np.add.at(out, tuple(positions), grad)
    return out


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype,np_dtype', [(ms.float32, np.float32), (ms.float16, np.float16)])
@pytest.mark.parametrize('dim,self_size', [
    (0, (4, 3)),
    (1, (2, 4)),
])
def test_npu_gather_backward(dtype, np_dtype, dim, self_size):
    """
    Feature: mint.npu.npu_gather_backward.
    Description: Compare the dense gather backward output with NumPy scatter-add.
    Expectation: Values and shape match for dim 0/1 and float32/float16.
    """
    grad_np = np.arange(1, 7, dtype=np_dtype).reshape(2, 3)
    index_np = np.array([[1, 0, 3], [0, 3, 1]], np.int64)
    grad = Tensor(grad_np)
    index = Tensor(index_np)
    actual = mint.npu.npu_gather_backward(grad, self_size, dim, index, False)
    expected = _gather_backward_ref(grad_np, self_size, dim, index_np)
    assert tuple(actual.shape) == tuple(self_size)
    np.testing.assert_allclose(actual.asnumpy(), expected, rtol=1e-3, atol=1e-3)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_gather_backward_contract():
    """
    Feature: mint.npu.npu_gather_backward contract.
    Description: Accept a list self_size; wrapper stays callable but not in __all__, and sparse_grad=True is rejected.
    Expectation: Signature/list conversion works and sparse mode raises ValueError.
    """
    from mindspore.mint.npu import npu_gather_backward
    assert mint.npu.npu_gather_backward is npu_gather_backward
    assert 'npu_gather_backward' not in mint.npu.__all__
    grad = Tensor(np.ones((2, 3), np.float32))
    index = Tensor(np.array([[1, 0, 2], [0, 2, 1]], np.int64))
    actual = npu_gather_backward(grad, [4, 3], 0, index, False)
    assert tuple(actual.shape) == (4, 3)
    with pytest.raises(ValueError):
        npu_gather_backward(grad, [4, 3], 0, index, True)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype,np_dtype', [(ms.float32, np.float32), (ms.float16, np.float16)])
def test_npu_gather_backward_accumulate(dtype, np_dtype):
    """
    Feature: mint.npu.npu_gather_backward accumulation.
    Description: Duplicate indices along dim 0 must be summed (scatter_add, not scatter).
    Expectation: Values equal NumPy add.at accumulation for fp32 and fp16.
    """
    grad_np = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np_dtype)
    index_np = np.array([[1, 1, 0], [1, 1, 0]], np.int64)
    self_size = (3, 3)
    actual = mint.npu.npu_gather_backward(Tensor(grad_np), self_size, 0, Tensor(index_np), False)
    expected = _gather_backward_ref(grad_np, self_size, 0, index_np)
    assert tuple(actual.shape) == self_size
    np.testing.assert_allclose(actual.asnumpy(), expected, rtol=1e-3, atol=1e-3)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_gather_backward_negative_dim():
    """
    Feature: mint.npu.npu_gather_backward negative dim.
    Description: dim=-1 is normalized to the last dimension and matches NumPy reference.
    Expectation: Values and shape match.
    """
    grad_np = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    index_np = np.array([[1, 0, 3], [0, 3, 1]], np.int64)
    self_size = (2, 4)
    actual = mint.npu.npu_gather_backward(Tensor(grad_np), self_size, -1, Tensor(index_np), False)
    expected = _gather_backward_ref(grad_np, self_size, -1, index_np)
    assert tuple(actual.shape) == self_size
    np.testing.assert_allclose(actual.asnumpy(), expected, rtol=1e-3, atol=1e-3)
