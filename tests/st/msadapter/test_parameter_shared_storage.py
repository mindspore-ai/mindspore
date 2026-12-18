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
"""Check Parameter data sharing and independent autograd state on Ascend."""

import numpy as np
import pytest

from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize("source_requires_grad", [False, True])
def test_parameter_mutation_preserves_shared_storage(source_requires_grad):
    """
    Feature: Parameter storage sharing.
    Description: Construct a parameter with the opposite gradient flag and update its data in place.
    Expectation: The source sees the update without its gradient flag being changed.
    """
    source = msa.arange(1, 3, dtype=msa.float32).requires_grad_(source_requires_grad)
    parameter = msa.nn.Parameter(source, requires_grad=not source_requires_grad)
    with msa.no_grad():
        parameter.add_(1.0)
    assert source.requires_grad == source_requires_grad
    assert parameter.requires_grad != source_requires_grad
    assert parameter.is_leaf
    np.testing.assert_array_equal(source.asnumpy(), [2.0, 3.0])
    np.testing.assert_array_equal(parameter.asnumpy(), [2.0, 3.0])


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.01)
def test_parameter_from_transposed_view_shares_storage():
    """
    Feature: Parameter storage sharing for view inputs.
    Description: Construct a parameter from a nonleaf transposed view and update it in place.
    Expectation: The leaf parameter shares writes with the view and base without changing source gradient flags.
    """
    base = msa.arange(1, 7, dtype=msa.float32).reshape(2, 3).requires_grad_(True)
    source = base.transpose(0, 1)
    assert not source.is_leaf
    parameter = msa.nn.Parameter(source, requires_grad=False)
    assert parameter.is_leaf
    assert not parameter.requires_grad
    with msa.no_grad():
        parameter.add_(10.0)
    assert base.requires_grad and source.requires_grad
    expected = np.arange(1, 7, dtype=np.float32).reshape(2, 3) + 10.0
    np.testing.assert_array_equal(base.asnumpy(), expected)
    np.testing.assert_array_equal(source.asnumpy(), expected.T)
    np.testing.assert_array_equal(parameter.asnumpy(), expected.T)
