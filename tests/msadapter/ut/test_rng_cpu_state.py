# Copyright 2026 Huawei Technologies Co., Ltd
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
"""Verify the CPU default generator uses the PyTorch MT19937 state and stream."""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import mindspore as ms
from mindspore import _op_plugin
from mindspore import msadapter as msa
import torch  # pylint: disable=wrong-import-order  # The adapter installs the torch proxy.

_CPU_STATE_SIZE = 5056
_PLUGIN_REQUIRED = pytest.mark.skipif(not _op_plugin.is_enabled(),
                                      reason="Requires the CPU op-plugin library")
pytestmark = _PLUGIN_REQUIRED
_FIRST_RAND_SEED_42 = [0.8822692632675171, 0.9150039553642273, 0.38286375999450684, 0.9593056440353394]


def test_cpu_rng_state_uses_pytorch_mt19937_state():
    """
    Feature: torch.get_rng_state reads the CPU default generator.
    Description: The CPU state is the libtorch MT19937 snapshot and restores exactly.
    Expectation: State is 5056 bytes and set_rng_state(get_rng_state()) is lossless.
    """
    with ms.DeviceCtx("CPU"):
        state = torch.get_rng_state()
        assert state.shape == msa.Size([_CPU_STATE_SIZE])
        assert state.dtype == msa.uint8
        torch.set_rng_state(state)
        assert np.array_equal(torch.get_rng_state().asnumpy(), state.asnumpy())
        with pytest.raises(RuntimeError):
            torch.set_rng_state(torch.zeros(16, dtype=msa.uint8))


def test_cpu_random_stream_matches_pytorch_mt19937():
    """
    Feature: CPU random operators consume the persistent CPU generator.
    Description: Sample random values and replay them from a saved CPU state.
    Expectation: Values equal PyTorch's MT19937 output and replay is identical.
    """
    with ms.DeviceCtx("CPU"):
        torch.manual_seed(42)
        start = torch.get_rng_state()
        first = torch.rand(4, dtype=msa.float32, device="cpu").asnumpy()
        np.testing.assert_array_equal(first, np.array(_FIRST_RAND_SEED_42, dtype=np.float32))
        assert not np.array_equal(torch.get_rng_state().asnumpy(), start.asnumpy())
        torch.set_rng_state(start)
        assert np.array_equal(torch.rand(4, dtype=msa.float32, device="cpu").asnumpy(), first)


def test_cpu_generator_is_independent_of_default():
    """
    Feature: torch.Generator('cpu') owns an independent MT19937 state.
    Description: Seed an explicit CPU generator without touching the default stream.
    Expectation: Default CPU state is unchanged and the generator has its own 5056-byte state.
    """
    with ms.DeviceCtx("CPU"):
        torch.manual_seed(42)
        default_state = torch.get_rng_state()
        generator = torch.Generator("cpu").manual_seed(7)
        assert generator.get_state().shape == msa.Size([_CPU_STATE_SIZE])
        assert np.array_equal(torch.get_rng_state().asnumpy(), default_state.asnumpy())


def test_mindspore_cpu_and_device_rng_state_api():
    """
    Feature: mindspore.get_cpu_rng_state / get_device_rng_state target one device.
    Description: Read and restore the CPU default generator through the MindSpore API.
    Expectation: The CPU state equals torch.get_rng_state and restores losslessly.
    """
    with ms.DeviceCtx("CPU"):
        torch.manual_seed(42)
        cpu_state = ms.get_cpu_rng_state()
        assert np.array_equal(cpu_state.asnumpy(), torch.get_rng_state().asnumpy())
        assert np.array_equal(ms.get_device_rng_state("CPU").asnumpy(), cpu_state.asnumpy())
        ms.set_cpu_rng_state(cpu_state)
        ms.set_device_rng_state(cpu_state, "CPU")


def test_default_generator_is_the_cpu_default():
    """
    Feature: torch.default_generator is the CPU default generator.
    Description: The default generator view and get_rng_state read the same instance.
    Expectation: States match on Ascend, and manual_seed returns that generator.
    """
    with ms.DeviceCtx("Ascend", 0):
        torch.manual_seed(7)
        state = torch.get_rng_state()
        assert state.shape == msa.Size([_CPU_STATE_SIZE])
        np.testing.assert_array_equal(torch.default_generator.get_state().asnumpy(), state.asnumpy())
        assert torch.manual_seed(9) is torch.default_generator
        np.testing.assert_array_equal(torch.default_generator.get_state().asnumpy(),
                                      torch.get_rng_state().asnumpy())
        assert torch.npu.get_rng_state().shape == msa.Size([16])


def test_cpu_default_generator_upgrades_after_plugin_load(tmp_path):
    """
    Feature: CPU default generator created before the op plugin is loaded.
    Description: Request the MindSpore CPU RNG API first, then import the adapter.
    Expectation: The default is swapped for the plugin generator and keeps its seed.
    """
    script = tmp_path / "late_plugin.py"
    script.write_text(textwrap.dedent("""
        import os
        import numpy as np
        plugin_path = os.environ.pop("MS_OP_PLUGIN_PATH")
        import mindspore as ms
        legacy = ms.get_cpu_rng_state()
        assert legacy.shape == (16,), legacy.shape
        seed = int(np.frombuffer(legacy.asnumpy().tobytes(), np.uint64)[0])
        os.environ["MS_OP_PLUGIN_PATH"] = plugin_path
        from mindspore import msadapter as msa
        import torch
        assert torch.get_rng_state().shape == (5056,)
        assert torch.default_generator.get_state().shape == (5056,)
        assert torch.initial_seed() == seed
    """))
    env = os.environ.copy()
    env["MS_OP_PLUGIN_PATH"] = env.get("MS_OP_PLUGIN_PATH") or _op_plugin._path  # pylint: disable=protected-access
    result = subprocess.run([sys.executable, str(script)], env=env,
                            capture_output=True, text=True, timeout=180, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
