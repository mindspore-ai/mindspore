# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
"""Dropout resolves Generator state only when sampling, in either execution mode."""
import numpy as np
import pytest
import mindspore as ms
from mindspore import mint
from mindspore.ops.auto_generate import dropout_ext_op
from tests.mark_utils import arg_mark


def _state():
    return ms.get_rng_state().asnumpy().copy()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('inplace', [False, True])
@pytest.mark.parametrize('p,training,shape', [(0., True, (8, 16)), (1., True, (8, 16)),
                                            (.3, False, (8, 16)), (.3, True, (0, 16))])
def test_dropout_no_sampling(compiled, inplace, p, training, shape):
    """
    Feature: Dropout default Generator.
    Description: Functional and Cell no-sampling branches preserve the full RNG state.
    Expectation: Both API forms agree and do not consume state, including first compilation.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    def sample(x):
        return mint.nn.functional.dropout(x, p, training, inplace)

    cell = mint.nn.Dropout(p, inplace)
    cell.set_train(training)
    calls = [sample, cell]
    if compiled:
        calls = [ms.jit(call, jit_level='O0') for call in calls]
    ms.manual_seed(42)
    before = _state()
    for call in calls:
        x = ms.Tensor(np.ones(shape, np.float32))
        out = call(x).asnumpy()
        expected = np.zeros(shape, np.float32) if p == 1 and training else np.ones(shape, np.float32)
        np.testing.assert_array_equal(out, expected)
        np.testing.assert_array_equal(_state(), before)
        if inplace:
            np.testing.assert_array_equal(x.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('inplace', [False, True])
@pytest.mark.parametrize('size', [128, 800000])
def test_dropout_generator_execution(inplace, size):
    """
    Feature: Dropout execution-time Generator.
    Description: Compare repeated and mixed graph/eager launches and their gradients.
    Expectation: Same mask stream, with no extra RNG reservation in backward.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    def sample(x):
        return mint.nn.functional.dropout(mint.clone(x), .3, True, inplace)

    compiled = ms.jit(sample, jit_level='O0')
    x = ms.Tensor(np.ones((size,), np.float32))
    ms.manual_seed(42)
    expected = [sample(x).asnumpy() for _ in range(2)]
    expected_state = _state()
    for calls in [(compiled, compiled), (sample, compiled), (compiled, sample)]:
        ms.manual_seed(42)
        for index, call in enumerate(calls):
            np.testing.assert_array_equal(call(x).asnumpy(), expected[index])
        np.testing.assert_array_equal(_state(), expected_state)
    for grad in [ms.grad(sample), ms.jit(ms.grad(sample), jit_level='O0')]:
        ms.manual_seed(42)
        sample(x).asnumpy()
        forward_state = _state()
        ms.manual_seed(42)
        np.testing.assert_allclose(grad(x).asnumpy(), expected[0], rtol=1e-6, atol=0)
        np.testing.assert_array_equal(_state(), forward_state)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_dropout_explicit_generator_dynamic():
    """
    Feature: Internal Dropout Generator input.
    Description: Capture one explicit Generator in a dynamic graph and replay in eager mode.
    Expectation: Every launch uses the runtime shape and only advances the selected Generator.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    gen = ms.Generator().manual_seed(42)

    def sample(x):
        return dropout_ext_op(x, .3, gen._handle)[0]  # pylint: disable=protected-access

    compiled = ms.jit(sample, input_signature=(ms.Tensor(shape=[None], dtype=ms.float32),), jit_level='O0')
    before = _state()
    inputs = [ms.Tensor(np.ones((size,), np.float32)) for size in [128, 800000, 0, 128]]
    actual = [compiled(x).asnumpy() for x in inputs]
    state = gen.get_state().asnumpy()
    gen.manual_seed(42)
    for x, expected in zip(inputs, actual):
        np.testing.assert_array_equal(sample(x).asnumpy(), expected)
    np.testing.assert_array_equal(gen.get_state().asnumpy(), state)
    np.testing.assert_array_equal(_state(), before)


@arg_mark(plat_marks=['platform_ascend950'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.skip(reason="Pending Ascend 950 CI scheduling support.")
@pytest.mark.parametrize('size,increment', [(0, 0), (128, 4), (800000, 8)])
def test_dropout_ascend950_offset(size, increment):
    """
    Feature: Ascend 950 DropoutV3 RNG policy.
    Description: Verify the fused kernel's counter geometry.
    Expectation: State advances by the PTA DropoutV3 counter increment.
    """
    ms.manual_seed(42)
    x = ms.Tensor(np.ones((size,), np.float32))
    mint.nn.functional.dropout(x, .3).asnumpy()
    assert np.frombuffer(_state().tobytes(), dtype=np.uint64)[1] == increment
