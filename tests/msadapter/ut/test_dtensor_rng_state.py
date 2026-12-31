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
"""CPU view copies and accelerator RNG state used by distributed initialization."""

import os

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@pytest.mark.parametrize("offset", [12, 258])
def test_rng_state_slice_preserves_seed(offset):
    """Updating the last eight state bytes must preserve the seed and storage alias."""
    with ms.DeviceCtx("CPU", 0):
        seed = 0x102030405060708
        initial = np.array([seed, 0], dtype=np.uint64).view(np.uint8)
        state = msa.tensor(initial.copy())
        update = msa.tensor([offset], dtype=msa.uint64).view(msa.uint8)
        state[8:] = update
        expected = np.array([seed, offset], dtype=np.uint64).view(np.uint8)
        np.testing.assert_array_equal(state.asnumpy(), expected)
        assert state[8:].view(msa.int64).item() == offset


@pytest.mark.parametrize("source_view", [False, True])
@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard')
def test_cpu_slice_assignment_uses_logical_elements(source_view):
    """Native assignment to a CPU RNG byte slice retains its offset and alias."""
    with ms.DeviceCtx("Ascend", int(os.environ.get("DEVICE_ID", "0"))):
        base = msa.tensor(np.arange(16, dtype=np.uint8), device="cpu")
        original = base.asnumpy().copy()
        indices = slice(8, None)
        alias = base[indices]
        values = np.arange(20, 28, dtype=np.uint8)
        if source_view:
            src_base = msa.tensor(np.repeat(values, 2), device="cpu")
            src = src_base[1::2]
        else:
            src = msa.tensor(values, device="cpu")
        base[indices] = src
        original[indices] = values
        np.testing.assert_array_equal(base.asnumpy(), original)
        np.testing.assert_array_equal(alias.asnumpy(), values)


def test_cpu_copy_from_a_view_into_fresh_storage():
    """A copy into fresh CPU storage reads the source slice's offset and stride."""
    with ms.DeviceCtx("CPU", 0):
        values = np.arange(16, dtype=np.uint8)
        source = msa.tensor(values)[1::2]
        target = msa.empty((8,), dtype=msa.uint8, device="cpu")
        target.copy_(source)
        np.testing.assert_array_equal(target.asnumpy(), values[1::2])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard')
def test_cpu_bfloat16_view_copy():
    """View copies retain the existing bfloat16 copy support without conversion."""
    with ms.DeviceCtx("Ascend", int(os.environ.get("DEVICE_ID", "0"))):
        values = np.arange(16, dtype=np.float32)
        base = msa.tensor(values, dtype=msa.bfloat16, device="cpu")
        source = msa.tensor(np.arange(20, 28, dtype=np.float32), dtype=msa.bfloat16, device="cpu")
        base[8:] = source
        values[8:] = np.arange(20, 28, dtype=np.float32)
        np.testing.assert_array_equal(base.float().asnumpy(), values)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard')
def test_rng_state_current_device_fork():
    """DTensor random dispatch saves and restores the current rank's state by device."""
    index = int(os.environ.get("DEVICE_ID", "0"))
    with ms.DeviceCtx("Ascend", index):
        device = msa.device("npu", index)
        saved = msa.npu.get_rng_state(device)
        expected = saved.asnumpy().copy()
        with msa.random.fork_rng(devices=[device], device_type="npu"):
            msa.manual_seed(1234)
            msa.empty((2, 3), device=device).uniform_()
            state = msa.cuda.get_rng_state(index)
            assert not np.array_equal(state.asnumpy(), expected)
            msa.npu.set_rng_state(saved, device=device)
            np.testing.assert_array_equal(msa.npu.get_rng_state(str(device)).asnumpy(), expected)
            msa.manual_seed(4321)
        np.testing.assert_array_equal(msa.npu.get_rng_state().asnumpy(), expected)
        with pytest.raises(ValueError, match="cuda or npu"):
            msa.npu.get_rng_state("cpu")
        other = index + 1
        other_state = msa.npu.get_rng_state(other)
        msa.npu.set_rng_state(saved, other)
        np.testing.assert_array_equal(msa.npu.get_rng_state(other).asnumpy(), expected)
        np.testing.assert_array_equal(msa.npu.get_rng_state().asnumpy(), expected)
        msa.npu.set_rng_state(other_state, other)


@pytest.mark.parametrize("name", ["normal_", "uniform_", "kaiming_uniform_", "kaiming_normal_",
                                  "xavier_uniform_", "xavier_normal_"])
@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard')
def test_initializer_replays_explicit_generator(name):
    """Replaying a shard on a plain tensor must use only the requested generator."""
    with ms.DeviceCtx("Ascend", int(os.environ.get("DEVICE_ID", "0"))):
        generator = msa.Generator(device="npu")
        generator.manual_seed(1234)
        start = generator.get_state()
        default = msa.npu.get_rng_state().asnumpy().copy()
        tensor = msa.empty((2, 128), device="npu")
        initialize = getattr(msa.nn.init, name)
        assert initialize(tensor, generator=generator) is tensor
        first = tensor.asnumpy().copy()
        assert not np.array_equal(generator.get_state().asnumpy(), start.asnumpy())
        generator.set_state(start)
        initialize(tensor, generator=generator)
        np.testing.assert_array_equal(tensor.asnumpy(), first)
        np.testing.assert_array_equal(msa.npu.get_rng_state().asnumpy(), default)
