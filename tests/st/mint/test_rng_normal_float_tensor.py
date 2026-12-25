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
"""normal_float_tensor Generator execution and replay regression."""
import numpy as np
import pytest
import mindspore as ms
from mindspore import mint
from tests.mark_utils import arg_mark


def _make_sample(size):
    """Create an independent sampling sequence for this operator."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator(device="Ascend:0").manual_seed(42)
    x = ms.Tensor(np.full((size,), 0.3, np.float32))

    def sample(x):
        return mint.normal(1., x, generator=generator)

    return generator, x, sample


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('size', [128, 800000])
def test_normal_float_tensor_generator_execution(size):
    """
    Feature: Generator passed through the existing normal_float_tensor primitive.
    Description: Execute twice in Graph, restore, replay in eager and mixed modes.
    Expectation: Identical outputs and full states after restoring the same sequence.
    """
    generator, x, sample = _make_sample(size)

    compiled = ms.jit(sample, jit_level="O0")
    start = generator.get_state()
    first = compiled(x).asnumpy().copy()
    second = compiled(x).asnumpy().copy()
    end = generator.get_state().asnumpy()
    generator.set_state(start)
    np.testing.assert_array_equal(sample(x).asnumpy(), first)
    np.testing.assert_array_equal(sample(x).asnumpy(), second)
    np.testing.assert_array_equal(generator.get_state().asnumpy(), end)
    generator.set_state(start)
    np.testing.assert_array_equal(compiled(x).asnumpy(), first)
    np.testing.assert_array_equal(sample(x).asnumpy(), second)
    np.testing.assert_array_equal(generator.get_state().asnumpy(), end)


@arg_mark(plat_marks=['platform_ascend950'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.skip(reason="Pending Ascend 950 CI scheduling support.")
@pytest.mark.parametrize('size', [0, 128, 800000])
def test_normal_float_tensor_ascend950_offset(size):
    """
    Feature: Ascend 950 random-state consumption.
    Description: Execute two Graph calls with a fixed seed and input size.
    Expectation: The offset follows the A5 per-operator policy.
    """
    generator, x, sample = _make_sample(size)
    compiled = ms.jit(sample, jit_level="O0")
    start = generator.get_state()
    if size == 0:
        # CANN/PTA reject an empty std tensor for this overload.
        with pytest.raises(RuntimeError):
            compiled(x).asnumpy()
        np.testing.assert_array_equal(generator.get_state().asnumpy(), start.asnumpy())
        return
    compiled(x).asnumpy()
    compiled(x).asnumpy()
    end = generator.get_state().asnumpy()
    offset = np.frombuffer(end.tobytes(), dtype=np.int64)[1]
    assert offset == 2 * (0 if size == 0 else (4 if size == 128 else 8))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.float64, ms.bfloat16])
@pytest.mark.parametrize('case', ['scalar', 'vector', 'nan', 'strided'])
def test_tensor_std_rejected_before_generator_consumption(dtype, case):
    """
    Feature: Nonnegative Tensor standard deviation in PyNative.
    Description: Reject a negative element or NaN before consuming Generator state.
    Expectation: PTA RuntimeError contract and unchanged state.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator('Ascend:0').manual_seed(42)
    data = np.array(-1.0, np.float32) if case == 'scalar' else np.array([0.5, -1.0, 0.0], np.float32)
    if case == 'nan':
        data = np.array([0.5, np.nan, 0.0], np.float32)
    if case == 'strided':
        data = np.array([[0.5, 1.0, 2.0], [1.0, -1.0, 0.0]], np.float32)
    std = ms.Tensor(data, dtype)
    if case == 'strided':
        std = std.transpose(0, 1)
    start = generator.get_state().asnumpy().copy()
    with pytest.raises(RuntimeError, match='normal expects all elements of std >= 0.0'):
        mint.normal(0., std, generator=generator)
        ms.runtime.synchronize()
    np.testing.assert_array_equal(generator.get_state().asnumpy(), start)
