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
"""inplace_random Generator execution and replay regression."""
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
        return mint.clone(x).random_(-3, 100, generator=generator)

    return generator, x, sample


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('size', [0, 128, 800000])
def test_inplace_random_generator_execution(size):
    """
    Feature: Generator passed through the existing inplace_random primitive.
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
def test_inplace_random_ascend950_offset(size):
    """
    Feature: Ascend 950 random-state consumption.
    Description: Execute two Graph calls with a fixed seed and input size.
    Expectation: The offset follows the A5 per-operator policy.
    """
    generator, x, sample = _make_sample(size)
    compiled = ms.jit(sample, jit_level="O0")
    compiled(x).asnumpy()
    compiled(x).asnumpy()
    end = generator.get_state().asnumpy()
    offset = np.frombuffer(end.tobytes(), dtype=np.int64)[1]
    assert offset == 2 * (0 if size == 0 else (4 if size == 128 else 8))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.float64])
@pytest.mark.parametrize('transposed', [False, True])
def test_inplace_random_generator_layout(dtype, transposed):
    """
    Feature: Generator execution with floating types and strided inputs.
    Description: Replay two eager calls in Graph, using fresh in-place inputs.
    Expectation: Exact outputs and state, including float64 scalar precision.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator(device="Ascend:0").manual_seed(42)

    def sample(x):
        return x.random_(0, 100, generator=generator)

    def new_input():
        x = ms.Tensor(np.ones((8, 16)), dtype)
        return x.transpose(0, 1) if transposed else x

    start = generator.get_state()
    first = sample(new_input()).asnumpy().copy()
    second = sample(new_input()).asnumpy().copy()
    end = generator.get_state().asnumpy().copy()
    generator.set_state(start)
    compiled = ms.jit(sample, jit_level="O0")
    np.testing.assert_array_equal(compiled(new_input()).asnumpy(), first)
    np.testing.assert_array_equal(compiled(new_input()).asnumpy(), second)
    np.testing.assert_array_equal(generator.get_state().asnumpy(), end)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('mode', ['pynative', 'kbk'])
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.int32, ms.int64])
@pytest.mark.parametrize('overload', ['default', 'to', 'from', 'from_none'])
def test_inplace_random_overloads(mode, dtype, overload):
    """
    Feature: The generated Tensor.random_ overloads.
    Description: Select bounds, then restore and replay five consecutive calls.
    Expectation: Bounds, in-place writes and the full replayed state agree.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator(device="Ascend:0").manual_seed(42)

    def sample(x):
        if overload == 'default':
            return x.random_(generator=generator)
        if overload == 'to':
            return x.random_(42, generator=generator)
        if overload == 'from_none':
            return x.random_(3, None, generator=generator)
        return x.random_(3, 42, generator=generator)

    execute = ms.jit(sample, jit_level="O0") if mode == 'kbk' else sample
    x = ms.Tensor(np.zeros((17, 13), np.int32), dtype)
    start = generator.get_state()
    values = []
    for _ in range(5):
        value = execute(x).asnumpy().copy()
        np.testing.assert_array_equal(x.asnumpy(), value)
        assert np.all(value >= (3 if overload in ('from', 'from_none') else 0))
        if overload in ('to', 'from'):
            assert np.all(value < 42)
        values.append(value)
    end = generator.get_state().asnumpy().copy()
    generator.set_state(start)
    for expected in values:
        np.testing.assert_array_equal(execute(x).asnumpy(), expected)
    np.testing.assert_array_equal(generator.get_state().asnumpy(), end)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_inplace_random_required_nullable_and_keywords():
    """
    Feature: Required nullable bounds and keyword binding.
    Description: None is valid only for the supplied upper bound of the from overload.
    Expectation: Valid keywords run; missing or malformed arguments raise TypeError.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator(device="Ascend:0").manual_seed(42)
    x = ms.Tensor(np.zeros((17, 13), np.int32))
    result = x.random_(**{'from': 3, 'to': None}, generator=generator)
    assert np.all(result.asnumpy() >= 3)
    result = x.random_(to=42, generator=generator)
    assert np.all(result.asnumpy() < 42)
    # In the from overload, this positional argument binds to from, not to to.
    np.testing.assert_array_equal(x.random_(42, to=43, generator=generator).asnumpy(),
                                  np.full((17, 13), 42, np.int32))
    for kwargs in ({'from': 3}, {'from_': 3, 'to': 42}, {'to': None}):
        with pytest.raises(TypeError):
            x.random_(**kwargs, generator=generator)
            ms.runtime.synchronize()
    with pytest.raises(TypeError):
        x.random_(3.5, 42, generator=generator)
        ms.runtime.synchronize()
