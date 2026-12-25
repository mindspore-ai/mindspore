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
"""rand_like_ext Generator execution and replay regression."""
import numpy as np
import pytest
import mindspore as ms
from mindspore import mint
from mindspore.common.generator import default_generator
from tests.mark_utils import arg_mark


def _make_sample(size):
    """Create an independent sampling sequence for this operator."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = default_generator.manual_seed(42)
    x = ms.Tensor(np.full((size,), 0.3, np.float32))

    def sample(x):
        return mint.rand_like(x)

    return generator, x, sample


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('size', [0, 128, 800000])
def test_rand_like_ext_generator_execution(size):
    """
    Feature: Generator passed through the existing rand_like_ext primitive.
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
def test_rand_like_ext_ascend950_offset(size):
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
@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('size', [0, 128, 800000])
def test_rand_like_explicit_generator(compiled, size):
    """
    Feature: Public mint.rand_like generator keyword.
    Description: Queue five calls, restore the explicit state and replay in eager or KBK.
    Expectation: Outputs and states match while the default Generator stays unchanged.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.manual_seed(2026)
    default_state = default_generator.get_state().asnumpy().copy()
    generator = ms.Generator(device="Ascend:0").manual_seed(42)
    x = ms.Tensor(np.ones((size,), np.float32))

    def sample(value):
        return mint.rand_like(value, generator=generator)

    start = generator.get_state()
    expected_outputs = [sample(x) for _ in range(5)]
    ms.runtime.synchronize()
    expected = [value.asnumpy().copy() for value in expected_outputs]
    end = generator.get_state().asnumpy().copy()
    generator.set_state(start)
    run = ms.jit(sample, jit_level="O0") if compiled else sample
    outputs = [run(x) for _ in range(5)]
    ms.runtime.synchronize()
    for output, reference in zip(outputs, expected):
        np.testing.assert_array_equal(output.asnumpy(), reference)
    np.testing.assert_array_equal(generator.get_state().asnumpy(), end)
    np.testing.assert_array_equal(default_generator.get_state().asnumpy(), default_state)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('bad_generator', [7, object()])
def test_rand_like_generator_type(bad_generator):
    """
    Feature: Public mint.rand_like generator type.
    Description: Reject objects that are not Generator instances before sampling.
    Expectation: TypeError and an unchanged default random state, as in PTA.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor(np.ones((2,), np.float32))
    before = default_generator.get_state().asnumpy().copy()
    with pytest.raises(TypeError):
        mint.rand_like(x, generator=bad_generator)
        ms.runtime.synchronize()
    np.testing.assert_array_equal(default_generator.get_state().asnumpy(), before)
