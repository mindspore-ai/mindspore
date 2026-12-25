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
"""randperm_ext Generator execution and replay regression."""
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
        return mint.randperm(x.shape[0], generator=generator)

    return generator, x, sample


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('size', [0, 128, 800000])
def test_randperm_ext_generator_execution(size):
    """
    Feature: Generator passed through the existing randperm_ext primitive.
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
def test_randperm_ext_ascend950_offset(size):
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
    assert offset == 2 * 12


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('pin_memory', [False, True, None])
def test_randperm_public_device_and_pin_memory(pin_memory):
    """
    Feature: Randperm allocation options.
    Description: Explicit device and dtype=None preserve the NPU factory path.
    Expectation: An Ascend int64 permutation and no state consumption for a meta output.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator(device="Ascend:0").manual_seed(42)
    output = mint.randperm(8, generator=generator, dtype=None, device="Ascend", pin_memory=pin_memory)
    ms.runtime.synchronize()
    assert output.dtype == ms.int64 and 'Ascend' in str(output.device)
    np.testing.assert_array_equal(np.sort(output.asnumpy()), np.arange(8))
    state = generator.get_state().asnumpy().copy()
    meta = mint.randperm(8, generator=generator, device="meta")
    ms.runtime.synchronize()
    assert meta.shape == (8,) and 'meta' in str(meta.device).lower()
    np.testing.assert_array_equal(state, generator.get_state().asnumpy())
