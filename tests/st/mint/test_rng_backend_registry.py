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
"""Generator factory, default identity and execution-time resource regressions."""
import os
import subprocess
import sys
import textwrap
import numpy as np
import pytest
import mindspore as ms
from mindspore import mint
from mindspore.common.generator import default_generator
from mindspore._c_expression import _get_default_generator
from mindspore.ops import auto_generate as P
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('overload', ['default', 'to', 'from_none'])
def test_generated_overloads_preserve_generator_identity(overload):
    """
    Feature: Public Generator objects at generated graph overload boundaries.
    Description: Alternate two Cells with distinct Generators and replay five calls.
    Expectation: Graph and eager use the same handles, without mixing Generator states.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    class Sampler(ms.nn.Cell):
        """Capture one public Generator without sharing another Cell's state."""

        def __init__(self, seed):
            super().__init__()
            self.generator = ms.Generator('Ascend:0').manual_seed(seed)

        def construct(self, x):
            if overload == 'default':
                return x.random_(generator=self.generator)
            if overload == 'to':
                return x.random_(42, generator=self.generator)
            return x.random_(3, None, generator=self.generator)

    cells = [Sampler(42), Sampler(2026)]
    eager = [Sampler(42), Sampler(2026)]
    initial = [cell.generator.get_state() for cell in cells]
    handles = [cell.generator._handle for cell in cells]  # pylint: disable=protected-access
    compiled = [ms.jit(cell.construct, jit_level='O0') for cell in cells]
    inputs = [ms.Tensor(np.zeros((17, 13), np.float32)) for _ in cells]
    expected = []
    schedule = [0, 1, 0, 1, 0]
    for index in schedule:
        expected.append(eager[index](inputs[index]).asnumpy().copy())
    for index, reference in zip(schedule, expected):
        np.testing.assert_array_equal(compiled[index](inputs[index]).asnumpy(), reference)
    end = [cell.generator.get_state().asnumpy().copy() for cell in cells]
    for index, cell in enumerate(cells):
        assert cell.generator._handle is handles[index]  # pylint: disable=protected-access
        np.testing.assert_array_equal(end[index], eager[index].generator.get_state().asnumpy())
        cell.generator.set_state(initial[index])
    for index, reference in zip(schedule, expected):
        np.testing.assert_array_equal(compiled[index](inputs[index]).asnumpy(), reference)
    for index, cell in enumerate(cells):
        np.testing.assert_array_equal(cell.generator.get_state().asnumpy(), end[index])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('api', ['random', 'add'])
def test_generated_overloads_reject_missing_required_keyword(api):
    """
    Feature: Required argument binding in generated graph overloads.
    Description: Supply an optional keyword while omitting a required argument.
    Expectation: Reject the overload with TypeError before looking up a default.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator('Ascend:0').manual_seed(42)

    def call(x):
        if api == 'random':
            return x.random_(**{'from': 3}, generator=generator)
        return mint.add(input=x, alpha=1)

    missing = 'to' if api == 'random' else 'other'
    with pytest.raises(TypeError, match="'" + missing + "'"):
        ms.jit(call, jit_level='O0')(ms.Tensor(np.ones((17, 13), np.float32)))
        ms.runtime.synchronize()


def state_words(generator):
    return np.frombuffer(generator.get_state().asnumpy().tobytes(), np.uint64)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_default_public_primitive_and_graph_share_state():
    """
    Feature: One default Generator per device.
    Description: Interleave public and direct Primitive calls, then replay after manual_seed.
    Expectation: Exact agreement with one explicit Generator and stable default identity.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    primitive = P.RandExt()
    handle = default_generator._handle  # pylint: disable=protected-access
    assert handle is _get_default_generator('Ascend', 0)
    explicit = ms.Generator('Ascend:0').manual_seed(42)
    expected = [mint.rand((128,), generator=explicit).asnumpy() for _ in range(3)]
    def direct():
        return primitive((128,), None, ms.float32, 'Ascend')
    compiled = ms.jit(direct, jit_level='O0')
    ms.manual_seed(42)
    actual = [mint.rand((128,)).asnumpy(), direct().asnumpy(), compiled().asnumpy()]
    for value, reference in zip(actual, expected):
        np.testing.assert_array_equal(value, reference)
    np.testing.assert_array_equal(default_generator.get_state().asnumpy(), explicit.get_state().asnumpy())
    ms.manual_seed(42)
    assert default_generator._handle is handle  # pylint: disable=protected-access
    np.testing.assert_array_equal(compiled().asnumpy(), expected[0])
    np.testing.assert_array_equal(mint.rand((128,)).asnumpy(), expected[1])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_backend_construction_clone_and_reject_wrong_device():
    """
    Feature: Backend-owned explicit Generator.
    Description: Bind the current device, clone, restore and check device mismatch.
    Expectation: Independent state and backend validation.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator().manual_seed(42)
    assert generator.device == 'Ascend:0'
    assert not hasattr(generator, '_seed')
    assert not hasattr(generator, '_offset')
    saved = generator.get_state()
    reference = mint.rand((128,), generator=generator).asnumpy()
    assert np.frombuffer(saved.asnumpy().tobytes(), np.uint64)[1] == 0
    advanced = generator.get_state().asnumpy().copy()
    clone = generator.clone_state()
    generator.manual_seed(7)
    assert clone.initial_seed() == 42
    np.testing.assert_array_equal(clone.get_state().asnumpy(), advanced)
    generator.set_state(saved)
    np.testing.assert_array_equal(mint.rand((128,), generator=generator).asnumpy(), reference)
    cpu = ms.Generator('CPU').manual_seed(91)
    assert cpu.device == 'CPU:0'
    with pytest.raises(ValueError, match='Ascend Generator'):
        mint.rand((128,), generator=cpu).asnumpy()
    bad = ms.Tensor(np.array([42, 3], np.uint64).view(np.uint8))
    with pytest.raises(ValueError, match='multiple of 4'):
        generator.set_state(bad)
    ms.manual_seed(13)
    assert cpu.initial_seed() == 91
    assert generator.initial_seed() == 42


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_legacy_step_and_sampling_share_backend_state():
    """
    Feature: Legacy consumers use the backend Generator resource.
    Description: Interleave a Graph step with public sampling, then restore.
    Expectation: Step advances the same state once, without compilation-time consumption.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator().manual_seed(42)
    def step():
        return generator._step(ms.Tensor(12, ms.int64))  # pylint: disable=protected-access
    compiled = ms.jit(step, jit_level='O0')
    reference = generator.clone_state()
    for _ in range(2):
        generator.manual_seed(42)
        reference.manual_seed(42)
        reference._step(ms.Tensor(12, ms.int64))  # pylint: disable=protected-access
        expected = mint.rand((128,), generator=reference).asnumpy()
        sampled_state = reference.get_state().asnumpy().copy()
        seed, offset = compiled()
        assert isinstance(seed, ms.Tensor) and isinstance(offset, ms.Tensor)
        assert int(seed) == 42 and int(offset) == 0
        assert state_words(generator)[1] == 12
        np.testing.assert_array_equal(mint.rand((128,), generator=generator).asnumpy(), expected)
        np.testing.assert_array_equal(generator.get_state().asnumpy(), sampled_state)
        seed, offset = compiled()
        assert isinstance(seed, ms.Tensor) and isinstance(offset, ms.Tensor)
        assert int(seed) == 42
        assert int(offset) == np.frombuffer(sampled_state.tobytes(), np.uint64)[1]
        reference._step(ms.Tensor(12, ms.int64))  # pylint: disable=protected-access
        np.testing.assert_array_equal(generator.get_state().asnumpy(), reference.get_state().asnumpy())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_defaults_lazily_inherit_seed_without_sharing_devices():
    """
    Feature: Global seeding reaches lazy backend defaults.
    Description: Seed before requesting a CPU default and preserve explicit generators.
    Expectation: Per-device identities and states stay separate across reseeding.
    """
    independent = ms.Generator('CPU').manual_seed(99)
    ms.manual_seed(123)
    cpu = _get_default_generator('CPU', 0)
    ascend = _get_default_generator('Ascend', 0)
    assert cpu is not ascend
    assert cpu.initial_seed() == ascend.initial_seed() == 123
    cpu_state = cpu.get_state().asnumpy().copy()
    # The CPU backend holds the libtorch MT19937 state when ms_op_plugin is loaded
    # and the legacy seed/offset state otherwise.
    assert cpu_state.dtype == np.uint8 and cpu_state.size in (16, 5056)
    mint.rand((128,)).asnumpy()
    np.testing.assert_array_equal(cpu.get_state().asnumpy(), cpu_state)
    ms.manual_seed(456)
    assert cpu is _get_default_generator('CPU', 0)
    assert cpu.initial_seed() == ascend.initial_seed() == 456
    assert independent.initial_seed() == 99


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_construction_binds_device_and_seed_precedes_initialization(tmp_path):
    """
    Feature: Construction binds the current device and defaults initialize lazily.
    Description: Create on CPU, set a global seed, then select Ascend in a fresh process.
    Expectation: The old object stays on CPU; the later Ascend default inherits the seed.
    """
    script = tmp_path / 'bind_generator.py'
    script.write_text(textwrap.dedent("""
        import numpy as np
        import mindspore as ms
        from mindspore import mint
        from mindspore.common.generator import default_generator
        ms.set_context(device_target='CPU', mode=ms.PYNATIVE_MODE)
        old = ms.Generator().manual_seed(91)
        explicit = ms.Generator('Ascend:0').manual_seed(17)
        assert explicit.device == 'Ascend:0'
        ms.manual_seed(42)
        ms.set_device('Ascend', 0)
        new = ms.Generator().manual_seed(42)
        assert old.device == 'CPU:0' and old.initial_seed() == 91
        assert explicit.initial_seed() == 17
        assert new.device == 'Ascend:0'
        np.testing.assert_array_equal(mint.rand((128,)).asnumpy(),
                                      mint.rand((128,), generator=new).asnumpy())
        assert default_generator.initial_seed() == 42
    """))
    result = subprocess.run([sys.executable, str(script)], env=os.environ.copy(),
                            capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_graph_state_restore_executes_on_each_launch():
    """
    Feature: Backend state restoration participates in Graph side effects.
    Description: Restore an explicit Generator inside a compiled graph on every call.
    Expectation: Repeated launches replay the saved state and update the same resource.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    generator = ms.Generator().manual_seed(42)
    saved = generator.get_state()
    expected = mint.rand((128,), generator=generator).asnumpy()
    expected_state = generator.get_state().asnumpy().copy()
    def restore_and_sample():
        generator.set_state(saved)
        return mint.rand((128,), generator=generator)
    compiled = ms.jit(restore_and_sample, jit_level='O0')
    for seed in [7, 9]:
        generator.manual_seed(seed)
        np.testing.assert_array_equal(compiled().asnumpy(), expected)
        np.testing.assert_array_equal(generator.get_state().asnumpy(), expected_state)
