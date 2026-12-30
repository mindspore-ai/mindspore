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
"""Explicit transfers and operator placement with strict Adapter device dispatch."""

import os

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize("non_blocking", [False, True])
def test_rng_state_roundtrip_across_devices(non_blocking):
    """Explicit H2D/D2H copies accept different input devices in strict mode."""
    with ms.DeviceCtx("Ascend", int(os.environ.get("DEVICE_ID", "0"))):
        state = msa.npu.get_rng_state()
        expected = state.asnumpy().copy()
        device_state = state.to("npu", non_blocking=non_blocking)
        host_state = device_state.to("cpu", non_blocking=non_blocking)
        ms.runtime.synchronize()
        assert device_state.device.type == "npu" and host_state.device.type == "cpu"
        np.testing.assert_array_equal(device_state.asnumpy(), expected)
        np.testing.assert_array_equal(host_state.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize("operation", ["normal", "init_uniform", "uniform", "kaiming_uniform"])
@pytest.mark.parametrize("custom_generator", [False, True])
@pytest.mark.parametrize("dtype", [msa.float32, msa.float16])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_npu_random_initialization_replays_host_rng(operation, custom_generator, dtype, requires_grad):
    """Replay NPU initialization from an RNG state snapshot stored on the host."""
    with ms.DeviceCtx("Ascend", int(os.environ.get("DEVICE_ID", "0"))), msa.no_grad():
        generator = (msa.Generator(device="npu") if custom_generator
                     else msa.npu.default_generators[int(os.environ.get("DEVICE_ID", "0"))])
        saved_state = generator.get_state()
        try:
            generator.manual_seed(1234)
            state = generator.get_state()
            tensor = msa.empty((64, 64), device="npu", dtype=dtype, requires_grad=requires_grad)

            def initialize():
                if operation == "normal":
                    return msa.nn.init.normal_(tensor, 2., .5, generator=generator)
                if operation == "init_uniform":
                    return msa.nn.init.uniform_(tensor, 1., 2., generator=generator)
                if operation == "kaiming_uniform":
                    return msa.nn.init.kaiming_uniform_(tensor, a=5**.5, generator=generator)
                return tensor.uniform_(1., 2., generator=generator)

            assert initialize() is tensor
            ms.runtime.synchronize()
            values = tensor.asnumpy().copy()
            after = generator.get_state().asnumpy().copy()
            assert not np.array_equal(after, state.asnumpy())
            generator.set_state(state)
            assert initialize() is tensor
            ms.runtime.synchronize()
            np.testing.assert_array_equal(tensor.asnumpy(), values)
            np.testing.assert_array_equal(generator.get_state().asnumpy(), after)
            assert tensor.dtype == dtype and tensor.device.type == "npu"
            assert tensor.requires_grad == requires_grad and tensor.is_leaf
            assert np.std(values.astype(np.float32)) > .01
            if operation == "normal":
                assert abs(np.mean(values.astype(np.float32)) - 2.) < .05
            elif operation == "kaiming_uniform":
                assert ((values >= -.125) & (values <= .125)).all()
            else:
                assert ((values >= 1.) & (values <= 2.)).all()
        finally:
            generator.set_state(saved_state)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize("name", ["normal_", "uniform_"])
def test_npu_random_mutation_backward_keeps_device(name):
    """Random mutation has a zero derivative on the same device as its input."""
    with ms.DeviceCtx("Ascend", int(os.environ.get("DEVICE_ID", "0"))), msa.enable_grad():
        source = msa.ones((2, 3), device="npu", requires_grad=True)
        value = source * 2
        assert getattr(value, name)() is value
        ms.runtime.synchronize()
        (gradient,) = msa.autograd.grad(value, source, msa.ones((2, 3), device="npu"))
        assert gradient.device.type == "npu"
        np.testing.assert_array_equal(gradient.asnumpy(), np.zeros((2, 3), dtype=np.float32))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard')
def test_mixed_device_computation_still_rejected():
    """Allowing explicit transfers must keep ordinary mixed-device ops invalid."""
    with ms.DeviceCtx("Ascend", int(os.environ.get("DEVICE_ID", "0"))):
        host = msa.ones((2,), device="cpu")
        accelerator = msa.ones((2,), device="npu")
        with pytest.raises(RuntimeError, match="Found multiple device types"):
            (host + accelerator).asnumpy()
        with pytest.raises(RuntimeError, match="Found multiple device types"):
            msa.normal(accelerator, host).asnumpy()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("dtype", [msa.float16, msa.bfloat16, msa.int32])
def test_npu_scalar_comparison_and_where(dtype):
    """Scalar comparisons and selection keep the input device and weak scalar dtype."""
    with ms.DeviceCtx("Ascend", int(os.environ.get("DEVICE_ID", "0"))):
        x = msa.tensor([-1, 1], device="npu", dtype=dtype)
        zero = 0 if dtype == msa.int32 else 0.0
        result = msa.where(x > zero, x, zero)
        assert result.dtype == x.dtype and result.device == x.device
        np.testing.assert_array_equal(result.float().asnumpy(), [0, 1])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_full_in_cpu_scope():
    """Explicit NPU fills and weak scalars keep their placement without changing the CPU default."""
    with ms.DeviceCtx("Ascend", int(os.environ.get("DEVICE_ID", "0"))):
        x = msa.tensor([-1., 1.], dtype=msa.float32, device="npu", requires_grad=True)
        with msa.device("cpu"):
            native = ms.mint.full((2,), 3, device="npu")
            scalar = msa.full((), 1.5, dtype=msa.float32, device="npu")
            assert native.device.type == scalar.device.type == "npu"
            np.testing.assert_array_equal(native.asnumpy(), [3, 3])
            assert scalar.item() == 1.5 and not scalar.requires_grad

            mask = x > 0
            result = msa.where(mask, x, 0.5)
            assert result.device.type == "npu" and result.dtype == x.dtype
            np.testing.assert_array_equal(result.asnumpy(), [0.5, 1.])
            np.testing.assert_array_equal(msa.where(mask, 1, 2.5).asnumpy(), [2.5, 1.])
            (gradient,) = msa.autograd.grad(result, x, msa.ones_like(x))
            np.testing.assert_array_equal(gradient.asnumpy(), [0., 1.])
            assert ms.get_current_device() == ("CPU", 0)
            assert msa.full((), 1.).device.type == "cpu"


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_random_operators_use_host_generator_state():
    """Sampling and dropout keep the data on NPU when the RNG state lives on CPU."""
    with ms.DeviceCtx("Ascend", int(os.environ.get("DEVICE_ID", "0"))):
        samples = msa.randint(0, 10, (8,))
        weights = msa.ones((2, 4), device="npu")
        indices = msa.multinomial(weights, 2, replacement=True)
        dropped = msa.nn.functional.dropout(weights, p=0.5, training=True)
        ms.runtime.synchronize()
        assert samples.device == indices.device == dropped.device == weights.device
        assert ((samples.asnumpy() >= 0) & (samples.asnumpy() < 10)).all()
        assert ((indices.asnumpy() >= 0) & (indices.asnumpy() < 4)).all()
        assert np.isin(dropped.asnumpy(), [0.0, 2.0]).all()
