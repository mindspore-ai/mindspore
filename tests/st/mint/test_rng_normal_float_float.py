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
"""normal_float_float Generator execution and replay regression."""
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
        return mint.normal(1., 2., x.shape, generator=generator)

    return generator, x, sample


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('size', [0, 128, 800000])
def test_normal_float_float_generator_execution(size):
    """
    Feature: Generator passed through the existing normal_float_float primitive.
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
def test_normal_float_float_ascend950_offset(size):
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
@pytest.mark.parametrize('std', [-1.0, -float('inf'), float('nan')])
def test_scalar_std_error_contract(std):
    """
    Feature: Scalar std validation in PyNative.
    Description: Reject negative and NaN std with the PTA exception contract.
    Expectation: RuntimeError without advancing the Generator.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator('Ascend:0').manual_seed(42)
    start = generator.get_state().asnumpy().copy()
    with pytest.raises(RuntimeError, match='normal expects std >= 0.0, but found std'):
        mint.normal(0., std, (2,), generator=generator)
        ms.runtime.synchronize()
    np.testing.assert_array_equal(generator.get_state().asnumpy(), start)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.float64, ms.bfloat16])
@pytest.mark.parametrize('pin_memory', [True, None])
def test_normal_factory_public_options(dtype, pin_memory):
    """
    Feature: Scalar Normal factory options and overload selection.
    Description: Bind named factory options and convert a zero-dimensional mean as a scalar.
    Expectation: Requested shape/dtype, exact replay, and no ignored size argument.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator(device="Ascend:0").manual_seed(42)
    mean = ms.Tensor(1., ms.float32)
    try:
        outputs = [mint.normal(mean=mean, std=0.5, size=(2, 3), generator=generator,
                               dtype=dtype, device="Ascend", pin_memory=pin_memory) for _ in range(5)]
        ms.runtime.synchronize()
    except RuntimeError as error:
        if dtype == ms.bfloat16 and "DT_BFLOAT16" in str(error):
            pytest.skip("aclnnNormalFloatFloat does not support bfloat16 in this CANN version.")
        raise
    generator.manual_seed(42)
    replay = [mint.normal(1., 0.5, (2, 3), generator=generator, dtype=dtype) for _ in range(5)]
    ms.runtime.synchronize()
    for actual, expected in zip(outputs, replay):
        assert actual.shape == (2, 3) and actual.dtype == dtype
        np.testing.assert_array_equal(actual.float().asnumpy(), expected.float().asnumpy())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('case', ['vector_size', 'missing_mean', 'positional_generator'])
def test_normal_rejects_invalid_overload(case):
    """
    Feature: Public Normal overload rejection.
    Description: Reject a non-scalar factory mean, omitted required mean and a positional Generator.
    Expectation: TypeError before consuming default or explicit RNG state.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator(device="Ascend:0").manual_seed(42)
    start = generator.get_state().asnumpy().copy()
    x = ms.Tensor([1., 2.], ms.float32)
    with pytest.raises(TypeError):
        if case == 'vector_size':
            mint.normal(x, 0.5, (2, 3), generator=generator)
        elif case == 'missing_mean':
            mint.normal(std=x, generator=generator)
        else:
            mint.normal(1., 0.5, (2, 3), generator)
        ms.runtime.synchronize()
    np.testing.assert_array_equal(start, generator.get_state().asnumpy())
