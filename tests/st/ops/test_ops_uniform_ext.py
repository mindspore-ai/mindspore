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

"""Regression tests for ops uniform ext."""
import numpy as np
import pytest

import mindspore
from mindspore import Tensor
from mindspore.ops.operations.random_ops import UniformExt
from mindspore.nn import Cell

from tests.mark_utils import arg_mark

rtol = 1e-3


class UniformExtCell(Cell):
    def __init__(self):
        super().__init__()
        self.uniform = UniformExt()
        self.generator = mindspore.Generator()

    def construct(self, x, from_, to):
        return self.uniform(x, from_, to, self.generator._handle)  # pylint: disable=protected-access


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=2048.00)
@pytest.mark.parametrize("context_mode", [
    mindspore.PYNATIVE_MODE,
    mindspore.GRAPH_MODE
])
def test_basic(context_mode):
    """
    Feature: UniformExt
    Description: UniformExt
    Expectation: Success
    """
    mindspore.set_context(jit_level='O0')
    mindspore.set_context(mode=context_mode)

    uniform_cell = UniformExtCell()

    x = random_input([10, 10, 10])
    from_ = 90.0
    to = 100.0

    uniform_cell.generator.manual_seed(41)
    state1 = uniform_cell.generator.get_state()
    output1 = uniform_cell(mindspore.tensor(x), from_, to).numpy()
    uniform_cell.generator.set_state(state1)
    expect1 = uniform_cell(mindspore.tensor(x), from_, to).numpy()
    uniform_cell.generator.manual_seed(42)
    state2 = uniform_cell.generator.get_state()
    output2 = uniform_cell(mindspore.tensor(x), from_, to).numpy()
    uniform_cell.generator.set_state(state2)
    expect2 = uniform_cell(mindspore.tensor(x), from_, to).numpy()
    np.testing.assert_allclose(output1, expect1, rtol=rtol)

    mean1 = output1.mean()
    std1 = output1.std()

    expect_mean1 = (from_ + to) / 2
    expect_std1 = (to - from_) / np.sqrt(12)

    assert np.isclose(mean1, expect_mean1, rtol=0.01)
    assert np.isclose(std1, expect_std1, rtol=0.1)

    mean2 = output2.mean()
    std2 = output2.std()

    expect_mean2 = (from_ + to) / 2
    expect_std2 = (to - from_) / np.sqrt(12)

    assert np.isclose(mean2, expect_mean2, rtol=0.01)
    assert np.isclose(std2, expect_std2, rtol=0.1)

    assert not np.allclose(output1, output2, rtol=rtol)
    assert not np.allclose(expect1, expect2, rtol=rtol)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=2048.00)
def test_op():
    """
    Feature: UniformExt with dynamic shape and Generator state.
    Description: Restore state outside Graph and compare consecutive eager samples.
    Expectation: Success
    """
    x1 = random_input((10, 10))
    x2 = random_input((10, 10, 10))

    from_ = 90.0
    to = 100.0

    net = UniformExtCell()
    net.set_inputs(Tensor(shape=None, dtype=mindspore.float32), from_, to)
    for x in (x1, x2):
        tensor = Tensor(x)
        mindspore.set_context(mode=mindspore.GRAPH_MODE, jit_level="O0")
        start = net.generator.get_state()
        first = net(tensor, from_, to).asnumpy()
        second = net(tensor, from_, to).asnumpy()
        end = net.generator.get_state().asnumpy()
        net.generator.set_state(start)
        mindspore.set_context(mode=mindspore.PYNATIVE_MODE)
        np.testing.assert_array_equal(net(tensor, from_, to).asnumpy(), first)
        np.testing.assert_array_equal(net(tensor, from_, to).asnumpy(), second)
        np.testing.assert_array_equal(net.generator.get_state().asnumpy(), end)


def random_input(shape):
    return np.random.rand(*shape).astype(np.float32)
