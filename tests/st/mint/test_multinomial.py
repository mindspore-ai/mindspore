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
# pylint: disable=unused-variable
"""Regression tests for multinomial."""
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, jit
from tests.st.ops.test_tools.test_op import TEST_OP
from tests.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    return np.random.uniform(0, 100, shape).astype(dtype)


def multinomial_forward_func(x, num_samples, replacement):
    return mint.multinomial(x, num_samples, replacement)


def multinomial_forward_dyn_func(x, num_samples, replacement):
    return mint.multinomial(x, num_samples, replacement).shape


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('explicit_generator', [False, True])
@pytest.mark.parametrize('replacement,num_samples', [(False, 1), (False, 2), (True, 1), (True, 2)])
def test_multinomial_empty_batch_rng_replay(compiled, explicit_generator, replacement, num_samples):
    """
    Feature: Empty-batch Multinomial RNG consumption.
    Description: Check two empty calls, the following random draw, and restored replay.
    Expectation: State advances according to PTA on each chip and the sequence replays exactly.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.manual_seed(1234)
    generator = ms.Generator(device="Ascend:0").manual_seed(1234) if explicit_generator else None
    get_state = generator.get_state if explicit_generator else ms.get_rng_state
    set_state = generator.set_state if explicit_generator else ms.set_rng_state
    is_a5 = ms.hal.get_device_name(0, 'Ascend').startswith('Ascend950')
    increment = (0 if replacement and num_samples != 1 else 4) if is_a5 else 12
    weights = ms.Tensor(np.empty((0, 3), np.float32))

    def sample(x):
        return mint.multinomial(x, num_samples, replacement, generator=generator)

    sample_fn = jit(sample, jit_level="O0") if compiled else sample
    start = get_state()
    expected_state = start.asnumpy().copy()
    for _ in range(2):
        output = sample_fn(weights)
        assert output.asnumpy().shape == (0, num_samples)
        assert output.dtype == ms.int64
        expected_state.view(np.uint64)[1] += increment
        np.testing.assert_array_equal(get_state().asnumpy(), expected_state)
    following = mint.rand((8,), generator=generator).asnumpy()
    end = get_state().asnumpy().copy()

    set_state(start)
    for _ in range(2):
        sample_fn(weights).asnumpy()
    np.testing.assert_array_equal(get_state().asnumpy(), expected_state)
    np.testing.assert_array_equal(mint.rand((8,), generator=generator).asnumpy(), following)
    np.testing.assert_array_equal(get_state().asnumpy(), end)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_multinomial_generator_mixed_replay():
    """
    Feature: A Generator shared by different random operators.
    Description: Restore a saved suffix containing Randperm and Multinomial.
    Expectation: Exact output and full-state replay without a hardware-specific offset.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator().manual_seed(42)
    weights = ms.Tensor([0.1, 0.2, 0.3, 0.4], ms.float32)
    mint.multinomial(weights, 2, True, generator=generator).asnumpy()
    saved = generator.get_state()
    perm = mint.randperm(7, generator=generator).asnumpy()
    after_perm = generator.get_state().asnumpy().copy()
    indices = mint.multinomial(weights, 2, False, generator=generator).asnumpy()
    end = generator.get_state().asnumpy().copy()

    generator.set_state(saved)
    np.testing.assert_array_equal(mint.randperm(7, generator=generator).asnumpy(), perm)
    np.testing.assert_array_equal(generator.get_state().asnumpy(), after_perm)
    np.testing.assert_array_equal(mint.multinomial(weights, 2, False, generator=generator).asnumpy(), indices)
    np.testing.assert_array_equal(generator.get_state().asnumpy(), end)


@arg_mark(plat_marks=['platform_ascend950'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.skip(reason="Pending Ascend 950 CI scheduling support.")
def test_multinomial_ascend950_generator_replay():
    """
    Feature: Ascend 950 Multinomial Philox consumption.
    Description: Share a generator with Randperm and replay a saved suffix.
    Expectation: Offsets follow the per-operator policy and replay is exact.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    def read_offset(generator):
        return np.frombuffer(generator.get_state().asnumpy().tobytes(), dtype=np.int64)[1]

    generator = ms.Generator().manual_seed(42)
    weights = ms.Tensor([0.1, 0.2, 0.3, 0.4], ms.float32)
    mint.multinomial(weights, 2, True, generator=generator).asnumpy()
    assert read_offset(generator) == 4
    saved = generator.get_state()
    perm = mint.randperm(7, generator=generator).asnumpy()
    assert read_offset(generator) == 16
    indices = mint.multinomial(weights, 2, False, generator=generator).asnumpy()
    assert read_offset(generator) == 20

    generator.set_state(saved)
    np.testing.assert_array_equal(mint.randperm(7, generator=generator).asnumpy(), perm)
    np.testing.assert_array_equal(mint.multinomial(weights, 2, False, generator=generator).asnumpy(), indices)
    assert read_offset(generator) == 20


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('device', [None, 'Ascend:0'])
def test_multinomial_generator_graph_pynative_state(device):
    """
    Feature: Generator resource shared between Graph and PyNative.
    Description: Capture a generator, execute twice, and replay in PyNative.
    Expectation: Compilation does not consume state; each execution consumes once.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator(device=device).manual_seed(42)
    weights = ms.Tensor(np.arange(1, 33, dtype=np.float32))

    @jit(jit_level="O0")
    def graph_sample(x):
        return mint.multinomial(x, 12, True, generator=generator)

    start = generator.get_state()
    first = graph_sample(weights).asnumpy()
    second = graph_sample(weights).asnumpy()
    end = generator.get_state().asnumpy()
    generator.set_state(start)
    np.testing.assert_array_equal(mint.multinomial(weights, 12, True, generator=generator).asnumpy(), first)
    np.testing.assert_array_equal(mint.multinomial(weights, 12, True, generator=generator).asnumpy(), second)
    np.testing.assert_array_equal(generator.get_state().asnumpy(), end)

    # Reusing an already compiled graph after restoration must use the new state.
    generator.set_state(start)
    np.testing.assert_array_equal(graph_sample(weights).asnumpy(), first)
    np.testing.assert_array_equal(mint.multinomial(weights, 12, True, generator=generator).asnumpy(), second)
    np.testing.assert_array_equal(generator.get_state().asnumpy(), end)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_multinomial_generator_independence_and_unused_output():
    """
    Feature: Generator identity and graph side effects.
    Description: Two generators in one graph, including an unused random output.
    Expectation: Both resources advance independently and match eager execution.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    first = ms.Generator(device="Ascend:0").manual_seed(42)
    second = first.clone_state()
    weights = ms.Tensor(np.arange(1, 33, dtype=np.float32))

    @jit(jit_level="O0")
    def graph_sample(x):
        mint.multinomial(x, 8, True, generator=first)
        return mint.multinomial(x, 8, True, generator=second)

    output = graph_sample(weights).asnumpy()
    np.testing.assert_array_equal(first.get_state().asnumpy(), second.get_state().asnumpy())
    next_output = mint.multinomial(weights, 8, True, generator=first).asnumpy()
    second.manual_seed(42)
    np.testing.assert_array_equal(mint.multinomial(weights, 8, True, generator=second).asnumpy(), output)
    np.testing.assert_array_equal(mint.multinomial(weights, 8, True, generator=second).asnumpy(), next_output)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_multinomial_generator_device_error_preserves_state():
    """
    Feature: Generator device validation.
    Description: Pass a CPU generator to the Ascend operator.
    Expectation: Reject the device before consuming random state.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator(device="CPU").manual_seed(42)
    start = generator.get_state().asnumpy()
    weights = ms.Tensor([1., 2., 3.], ms.float32)
    with pytest.raises(ValueError, match="Ascend Generator"):
        mint.multinomial(weights, 2, True, generator=generator).asnumpy()
    np.testing.assert_array_equal(generator.get_state().asnumpy(), start)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_multinomial_generator_dynamic_rows():
    """
    Feature: Dynamic-shape graph consumes RNG using execution-time dimensions.
    Description: Cross the 65535-distribution launch boundary without recompiling.
    Expectation: State and outputs match PyNative for both shapes.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator(device="Ascend:0").manual_seed(42)

    @jit(input_signature=(ms.Tensor(shape=[None, 2], dtype=ms.float32),), jit_level="O0")
    def graph_sample(x):
        return mint.multinomial(x, 2, True, generator=generator)

    for rows in (2, 65536):
        weights = ms.Tensor(np.tile(np.array([1., 2.], np.float32), (rows, 1)))
        start = generator.get_state()
        actual = graph_sample(weights).asnumpy()
        end = generator.get_state().asnumpy()
        generator.set_state(start)
        expected = mint.multinomial(weights, 2, True, generator=generator).asnumpy()
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(generator.get_state().asnumpy(), end)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_multinomial_generator_async_order():
    """
    Feature: Ordering between random operators sharing a Generator.
    Description: Queue Multinomial, Randperm, and Multinomial without reading outputs.
    Expectation: The queued sequence and synchronized replay consume the same state.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator().manual_seed(42)
    weights = ms.Tensor(np.arange(1, 33, dtype=np.float32))
    first = mint.multinomial(weights, 12, True, generator=generator)
    permutation = mint.randperm(17, generator=generator)
    last = mint.multinomial(weights, 12, False, generator=generator)
    end = generator.get_state().asnumpy()
    generator.manual_seed(42)
    np.testing.assert_array_equal(mint.multinomial(weights, 12, True, generator=generator).asnumpy(), first.asnumpy())
    np.testing.assert_array_equal(mint.randperm(17, generator=generator).asnumpy(), permutation.asnumpy())
    np.testing.assert_array_equal(mint.multinomial(weights, 12, False, generator=generator).asnumpy(), last.asnumpy())
    np.testing.assert_array_equal(generator.get_state().asnumpy(), end)


@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_multinomial_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function multinomial.
    Expectation: expect correct result.
    """
    g_m = ms.Generator()
    g_m.manual_seed(5)

    x0 = generate_random_input((2,), np.float32)
    x1 = generate_random_input((2, 3), np.float32)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output0 = multinomial_forward_func(ms.Tensor(x0), 1, True)
        output1 = multinomial_forward_func(ms.Tensor(x0), 2, True)
        output2 = multinomial_forward_func(ms.Tensor(x1), 6, True)
    else:
        output0 = (jit(multinomial_forward_func, jit_level="O0"))(ms.Tensor(x0), 1, True)
        output1 = (jit(multinomial_forward_func, jit_level="O0"))(ms.Tensor(x0), 2, True)
        output2 = (jit(multinomial_forward_func, jit_level="O0"))(ms.Tensor(x1), 6, True)

    assert output0.asnumpy().shape == (1,)
    assert output1.asnumpy().shape == (2,)
    assert output2.asnumpy().shape == (2, 6)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_multinomial_dynamic_shape():
    """
    Feature: dynamic shape forward, backward features.
    Description: test multinomial forward with dynamic shape.
    Expectation: expect correct result.
    """
    tensor_1 = ms.Tensor(generate_random_input((2, 3), np.float32))
    tensor_2 = ms.Tensor(generate_random_input((5,), np.float32))

    num_samples_1 = ms.mutable(2)
    num_samples_2 = ms.mutable(1)

    replacement_1 = ms.mutable(False)
    replacement_2 = ms.mutable(True)

    TEST_OP(multinomial_forward_dyn_func,
            [[tensor_1, num_samples_1, replacement_1], [tensor_2, num_samples_2, replacement_2]],
            disable_mode=['GRAPH_MODE_GE'],
            disable_case=['EmptyTensor',
                          'ScalarTensor'],
            case_config={'disable_grad': True,
                         'deterministic_use_origin_inputs': True})


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_multinomial_bfloat16(mode):
    """
    Feature: test multinomial functional API.
    Description: testcase for multinomial functional API.
    Expectation: the result match with expected result.
    """
    x = generate_random_input((2, 3), np.float32)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = multinomial_forward_func(ms.Tensor(x, dtype=ms.bfloat16), 6, True)
    else:
        output = (jit(multinomial_forward_func, jit_level="O0"))(ms.Tensor(x, dtype=ms.bfloat16), 6, True)

    assert output.asnumpy().shape == (2, 6)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('invalid', [7, object()])
def test_multinomial_public_generator_type(invalid):
    """
    Feature: Public Generator validation.
    Description: Pass an integer or unrelated object to generator.
    Expectation: TypeError before attribute access or random-state consumption.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor([1., 2.], ms.float32)
    state = ms.get_rng_state().asnumpy().copy()
    with pytest.raises(TypeError):
        mint.multinomial(x, 1, generator=invalid)
        ms.runtime.synchronize()
    np.testing.assert_array_equal(state, ms.get_rng_state().asnumpy())
