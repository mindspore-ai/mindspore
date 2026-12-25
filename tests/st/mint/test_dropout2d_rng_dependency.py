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
"""Dropout2d shares the Generator stream and differentiates the saved channel mask."""
import numpy as np
import pytest
import mindspore as ms
from mindspore import mint
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32])
@pytest.mark.parametrize('p,training', [(0., True), (1., True), (0.3, True), (0.3, False)])
@pytest.mark.parametrize('inplace', [False, True])
def test_dropout2d_rng_dependency(compiled, dtype, p, training, inplace):
    """
    Feature: Dropout2d's Generator-backed channel sampling.
    Description: Check forward replay, mask derivative and backward RNG consumption.
    Expectation: Exactly one mask scaling in backward, including the in-place path.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    def sample(x):
        return mint.nn.functional.dropout2d(mint.clone(x), p, training, inplace)

    forward = ms.jit(sample, jit_level='O0') if compiled else sample
    backward = ms.grad(sample)
    if compiled:
        backward = ms.jit(backward, jit_level='O0')
    x = ms.Tensor(np.ones((2, 4, 3, 3), np.float32), dtype)
    ms.manual_seed(42)
    before = ms.get_rng_state().asnumpy().copy()
    expected = forward(x).asnumpy().copy()
    forward_state = ms.get_rng_state().asnumpy().copy()
    if p == 0 or p == 1 or not training:
        np.testing.assert_array_equal(forward_state, before)
    ms.manual_seed(42)
    np.testing.assert_array_equal(backward(x).asnumpy(), expected)
    np.testing.assert_array_equal(ms.get_rng_state().asnumpy(), forward_state)
