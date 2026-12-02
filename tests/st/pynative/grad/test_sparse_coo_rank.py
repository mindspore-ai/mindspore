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
"""Rank-independent COO metadata and retained gradient round trips."""
import numpy as np
import pytest
import mindspore as ms
from mindspore.common._sparse_tensor import COOTensor
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('shape,sparse_dim', [((), 0), ((4,), 1), ((2, 3, 4), 0),
                                             ((2, 3, 4), 1), ((2, 3, 4), 2), ((2, 3, 4), 3)])
def test_coo_gradient_rank_metadata(shape, sparse_dim):
    """
    Feature: Arbitrary-rank COO gradient metadata.
    Description: Sparse and trailing dense dimensions are preserved through native retained gradient storage.
    Expectation: Coordinates, values, dtype and dense shape round trip without densification.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    indices = np.zeros((2, sparse_dim), dtype=np.int64)
    values = np.ones((2,) + shape[sparse_dim:], dtype=np.float32)
    gradient = COOTensor(ms.Tensor(indices), ms.Tensor(values), shape)
    parameter = ms.Parameter(ms.Tensor(np.zeros(shape), ms.float32))
    parameter._grad = gradient  # pylint: disable=protected-access
    retained = parameter._grad  # pylint: disable=protected-access
    assert isinstance(retained, COOTensor)
    assert retained.shape == shape
    assert retained.sparse_dim() == sparse_dim
    np.testing.assert_array_equal(retained.indices.asnumpy(), indices)
    np.testing.assert_array_equal(retained.values.asnumpy(), values)
    parameter._grad = None  # pylint: disable=protected-access


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
def test_coo_gradient_rank_validation():
    """
    Feature: Arbitrary-rank COO shape validation.
    Description: Invalid coordinate width, mismatched nnz and dense value dimensions are rejected.
    Expectation: Each malformed sparse object fails during construction.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    for indices_shape, values_shape, dense_shape in [((2, 4), (2,), (2, 3, 4)),
                                                    ((2, 1), (1, 3, 4), (2, 3, 4)),
                                                    ((2, 1), (2, 4, 3), (2, 3, 4)),
                                                    ((1, 1), (1, 3), (0, 3))]:
        with pytest.raises(ValueError):
            COOTensor(ms.Tensor(np.zeros(indices_shape), ms.int64),
                      ms.Tensor(np.ones(values_shape), ms.float32), dense_shape)
