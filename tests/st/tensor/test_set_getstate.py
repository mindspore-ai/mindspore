# Copyright 2025 Huawei Technologies Co., Ltd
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
"""Check Tensor serialization and restoration through the pickle protocol."""

import pickle
import pytest
from mindspore import Tensor
from mindspore._c_expression import TensorPy as Tensor_
import numpy as np

from tests.mark_utils import arg_mark

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_set_getstate_bypickle():
    """
    Feature: TensorPy.__setstate__ TensorPy.__getstate__
    Description: Verify the result of __setstate__ && __getstate__
    Expectation: success
    """
    x = Tensor(np.ones((3, 3)))
    x = Tensor_(x)
    serialized_data = pickle.dumps(x)
    deserialized_obj = pickle.loads(serialized_data)
    assert np.allclose(deserialized_obj.asnumpy(), np.ones((3, 3)))


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("dtype", [np.dtype(np.int32), np.dtype(np.int32).newbyteorder("S")])
def test_setstate_copies_numpy_views(dtype):
    """
    Feature: TensorPy.__setstate__
    Description: Pass NumPy views directly to the native constructor without Python input normalization.
    Expectation: Restore the logical values in native byte order and independent storage.
    """
    base = np.arange(24, dtype=dtype).reshape(4, 6)
    for array in (base, base.T, base[::2, 1::2], base[::-1, ::-2], np.broadcast_to(base[0], base.shape),
                  base[:0], base[1:2, 2:3].reshape(())):
        tensor = Tensor_.__new__(Tensor_)
        tensor.__setstate__((array,))
        result = tensor.asnumpy()
        assert result.shape == array.shape and result.dtype == np.int32
        assert not np.shares_memory(result, array)
        np.testing.assert_array_equal(result, array)
