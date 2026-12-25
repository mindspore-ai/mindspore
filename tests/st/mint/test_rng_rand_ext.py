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
"""rand_ext Generator execution and replay regression."""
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
        return mint.rand(x.shape, generator=generator)

    return generator, x, sample


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('size', [0, 128, 800000])
def test_rand_ext_generator_execution(size):
    """
    Feature: Generator passed through the existing rand_ext primitive.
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
def test_rand_ext_ascend950_offset(size):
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
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.bfloat16])
def test_rand_public_named_size(dtype):
    """
    Feature: Public factory argument binding.
    Description: Compare named size/device/dtype/pin_memory with the positional form for five calls.
    Expectation: Exact replay, correct metadata and unchanged default Generator.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator(device="Ascend:0").manual_seed(42)
    default = ms.get_rng_state().asnumpy().copy()
    outputs = [mint.rand(size=(2, 3), generator=generator, dtype=dtype,
                          device="Ascend", pin_memory=False) for _ in range(5)]
    ms.runtime.synchronize()
    end = generator.get_state().asnumpy().copy()
    generator.manual_seed(42)
    replay = [mint.rand(2, 3, generator=generator, dtype=dtype) for _ in range(5)]
    ms.runtime.synchronize()
    for actual, expected in zip(outputs, replay):
        assert actual.shape == (2, 3) and actual.dtype == dtype
        np.testing.assert_array_equal(actual.float().asnumpy(), expected.float().asnumpy())
    np.testing.assert_array_equal(end, generator.get_state().asnumpy())
    np.testing.assert_array_equal(default, ms.get_rng_state().asnumpy())
    with pytest.raises(RuntimeError):
        mint.rand(2, 3, generator=generator, device="Ascend", pin_memory=True)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_rand_pin_memory_none():
    """
    Feature: Nullable factory allocation option.
    Description: An explicit None has the same semantics as pin_memory=False.
    Expectation: Exact values and equal Generator consumption.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator(device="Ascend:0").manual_seed(42)
    actual = mint.rand(size=(2, 3), generator=generator, pin_memory=None)
    ms.runtime.synchronize()
    state = generator.get_state().asnumpy().copy()
    generator.manual_seed(42)
    expected = mint.rand(size=(2, 3), generator=generator, pin_memory=False)
    ms.runtime.synchronize()
    np.testing.assert_array_equal(actual.asnumpy(), expected.asnumpy())
    np.testing.assert_array_equal(state, generator.get_state().asnumpy())
