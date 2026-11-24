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
"""inplace_exponential Generator execution and replay regression."""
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
        return mint.clone(x).exponential_(2., generator=generator)

    return generator, x, sample


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('size', [0, 128, 800000])
def test_inplace_exponential_generator_execution(size):
    """
    Feature: Generator passed through the existing inplace_exponential primitive.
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
def test_inplace_exponential_ascend950_offset(size):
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
def test_inplace_exponential_generator_layout(dtype, transposed):
    """
    Feature: Generator execution with floating types and strided inputs.
    Description: Replay two eager calls in Graph, using fresh in-place inputs.
    Expectation: Exact outputs and state, including float64 scalar precision.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator(device="Ascend:0").manual_seed(42)

    def sample(x):
        return x.exponential_(2.3, generator=generator)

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
@pytest.mark.parametrize('compiled', [False, True])
def test_exponential_infinite_lambda_preserves_state(compiled):
    """
    Feature: Exponential positive-infinity short circuit.
    Description: Sample with an infinite lambda in eager and Graph execution.
    Expectation: All zeros without consuming Generator state.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator(device="Ascend:0").manual_seed(42)
    lambd = float('inf')

    def sample(x):
        return x.exponential_(lambd, generator=generator)

    fn = ms.jit(sample, jit_level="O0") if compiled else sample
    state = generator.get_state().asnumpy().copy()
    x = ms.Tensor(np.ones((128,), np.float32))
    np.testing.assert_array_equal(fn(x).asnumpy(), np.zeros((128,), np.float32))
    np.testing.assert_array_equal(generator.get_state().asnumpy(), state)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('compiled', [False, True])
def test_exponential_fp16_five_calls_remain_positive(compiled):
    """
    Feature: Generator-based FP16 exponential sampling.
    Description: Sample five consecutive times in PyNative and KBK with a fixed seed.
    Expectation: Every result is finite and strictly positive.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator(device="Ascend:0").manual_seed(42)

    def sample(x):
        return x.exponential_(1.25, generator=generator)

    if compiled:
        sample = ms.jit(sample, jit_level="O0")
    value = ms.Tensor(np.ones((17, 13)), ms.float16)
    for _ in range(5):
        output = sample(value).asnumpy()
        assert np.all(output > 0), "Finite positive lambda must not generate zero samples"


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('invalid', [7, object()])
def test_exponential_public_generator_type(invalid):
    """
    Feature: Public Generator validation.
    Description: Pass an integer or unrelated object to generator.
    Expectation: TypeError before attribute access or random-state consumption.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor([1., 2.], ms.float32)
    state = ms.get_rng_state().asnumpy().copy()
    with pytest.raises(TypeError):
        x.exponential_(generator=invalid)
        ms.runtime.synchronize()
    np.testing.assert_array_equal(state, ms.get_rng_state().asnumpy())
