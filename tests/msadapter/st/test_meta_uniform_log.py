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
"""Explicit meta operations under Ascend, with real-device negative controls."""

import os

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from mindspore.common.api import _pynative_executor
from tests.mark_utils import arg_mark


@pytest.fixture(autouse=True)
def ascend_context():
    """Run in PyNative Ascend without requiring the caller to select a mode."""
    old_mode = ms.get_context("mode")
    old_grad_flag = _pynative_executor.grad_flag()
    ms.set_context(mode=ms.PYNATIVE_MODE)
    # Expected native errors clear the flag enabled by the Adapter import.
    _pynative_executor.set_grad_flag(True)
    try:
        with ms.DeviceCtx("Ascend", int(os.environ.get("DEVICE_ID", "0"))), msa.enable_grad():
            yield
    finally:
        _pynative_executor.set_grad_flag(old_grad_flag)
        ms.set_context(mode=old_mode)


@pytest.mark.parametrize("shape", [(), (0, 3), (2, 3)])
@pytest.mark.parametrize("dtype", [msa.float16, msa.float32, msa.bfloat16])
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_meta_uniform_identity_version_and_rng(shape, dtype):
    """
    Feature: Explicit meta uniform under a real execution device.
    Description: Apply uniform_ without a meta DeviceCtx and compare identity, version and RNG state.
    Expectation: No data allocation or sampling occurs; the original tensor is returned with its version incremented.
    """
    source = msa.empty(shape, device="meta", dtype=dtype)
    generator = msa.Generator().manual_seed(123)
    state = generator.get_state().asnumpy().copy()
    version = source._version  # pylint: disable=protected-access
    result = source.uniform_(1, 16, generator=generator)
    ms.runtime.synchronize()
    assert result is source
    assert source._version == version + 1  # pylint: disable=protected-access
    assert source.is_meta and source.data_ptr() == 0
    assert tuple(source.shape) == shape and source.dtype == dtype
    np.testing.assert_array_equal(generator.get_state().asnumpy(), state)


@pytest.mark.parametrize("dtype,expected_dtype", [(msa.float32, msa.float32), (msa.float16, msa.float16),
                                                 (msa.int32, msa.float32), (msa.bool, msa.float32)])
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_meta_log_infers_output(dtype, expected_dtype):
    """
    Feature: Meta log metadata inference.
    Description: Apply log to floating and integral meta tensors outside a meta DeviceCtx.
    Expectation: A distinct storage-free meta result has the inferred shape and dtype.
    """
    source = msa.empty((2, 3), device="meta", dtype=dtype)
    result = source.log()
    ms.runtime.synchronize()
    assert result is not source
    assert result.is_meta and result.data_ptr() == 0
    assert tuple(result.shape) == (2, 3)
    assert result.dtype == expected_dtype


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_meta_mixed_inputs_only_infer_metadata():
    """
    Feature: Existing mixed-input meta inference contract.
    Description: Combine a real Ascend tensor with a meta tensor without selecting a meta DeviceCtx.
    Expectation: The result is storage-free meta metadata and the real operand is unchanged.
    """
    data = np.array([1., 2.], dtype=np.float32)
    real = msa.tensor(data)
    meta = msa.empty((2,), device="meta")
    result = ms.mint.add(real, meta)
    _pynative_executor.sync()
    assert result.is_meta and result.data_ptr() == 0
    assert tuple(result.shape) == (2,) and result.dtype == msa.float32
    np.testing.assert_array_equal(real.asnumpy(), data)


@pytest.mark.parametrize("method", ["add_", "sub_"])
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_real_inplace_arithmetic_with_meta_operand(method):
    """
    Feature: Mixed real and meta inplace arithmetic.
    Description: Use a meta operand with an Ascend target and synchronize the PyBoost result.
    Expectation: The result aliases the unchanged real target and its version advances once.
    """
    data = np.array([1., 2.], dtype=np.float32)
    target = msa.tensor(data, device="npu")
    other = msa.empty(data.shape, device="meta")
    version = target._version  # pylint: disable=protected-access
    result = getattr(target, method)(other)
    _pynative_executor.sync()
    assert not result.is_meta and result.data_ptr() == target.data_ptr()
    assert target._version == version + 1  # pylint: disable=protected-access
    np.testing.assert_array_equal(target.asnumpy(), data)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_meta_inplace_copy_direction():
    """
    Feature: Copy between a meta tensor and an Ascend tensor.
    Description: Exercise both directions with the same shape and dtype.
    Expectation: A meta target accepts the copy, but a meta source cannot supply real data.
    """
    real = msa.tensor([1., 2.], device="npu")
    meta = msa.empty((2,), device="meta", dtype=real.dtype)
    result = meta.copy_(real)
    _pynative_executor.sync()
    assert result.is_meta and result.data_ptr() == 0
    with pytest.raises(NotImplementedError, match="Cannot copy out of meta tensor"):
        real.copy_(meta)
        _pynative_executor.sync()


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_meta_uniform_keeps_argument_checks():
    """
    Feature: Meta uniform native validation.
    Description: Pass an invalid bound type, then initialize a complex meta tensor.
    Expectation: Invalid bounds are rejected and complex metadata is preserved as in Torch.
    """
    source = msa.empty((2,), device="meta")
    with pytest.raises(TypeError):
        source.uniform_("invalid", 16)
        _pynative_executor.sync()
    complex_source = msa.empty((2,), device="meta", dtype=msa.complex64)
    result = complex_source.uniform_(1, 16)
    _pynative_executor.sync()
    assert result is complex_source and result.is_meta and result.dtype == msa.complex64


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_meta_log_gradient_and_uniform_leaf_guard():
    """
    Feature: Meta autograd and inplace safety.
    Description: Backpropagate through log using an explicit meta gradient and try uniform_ on a grad leaf.
    Expectation: The log gradient stays meta, and normal inplace leaf protection remains active.
    """
    source = msa.empty((2, 3), device="meta", requires_grad=True)
    result = source.log()
    ms.runtime.synchronize()
    assert result.requires_grad
    result.backward(msa.empty_like(result))
    ms.runtime.synchronize()
    assert source.grad is not None and source.grad.is_meta
    assert tuple(source.grad.shape) == tuple(source.shape)
    with pytest.raises(RuntimeError):
        source.uniform_(1, 16)
        _pynative_executor.sync()


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_meta_nonleaf_uniform_backward():
    """
    Feature: Inplace meta uniform autograd.
    Description: Fill a nonleaf meta tensor and backpropagate an explicit meta gradient.
    Expectation: Inplace identity is preserved and the original leaf receives a meta gradient.
    """
    source = msa.empty((2, 3), device="meta", requires_grad=True)
    intermediate = source.log()
    result = intermediate.uniform_(1, 16)
    ms.runtime.synchronize()
    assert result is intermediate
    result.backward(msa.empty_like(result))
    ms.runtime.synchronize()
    assert source.grad is not None and source.grad.is_meta
    assert tuple(source.grad.shape) == tuple(source.shape)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_ascend_uniform_and_log_negative_controls():
    """
    Feature: Real Ascend uniform and log regressions.
    Description: Sample a real tensor and differentiate log on positive, nonuniform real input.
    Expectation: Samples respect the requested interval and log values and gradients match NumPy.
    """
    source = msa.empty((32,), device="npu")
    result = source.uniform_(1, 16)
    ms.runtime.synchronize()
    assert not result.is_meta
    values = result.asnumpy()
    assert np.all(values >= 1) and np.all(values < 16)
    data = np.array([1., 2., 4.], dtype=np.float32)
    x = msa.tensor(data, device="npu", requires_grad=True)
    y = x.log()
    ms.runtime.synchronize()
    y.backward(msa.ones_like(y))
    ms.runtime.synchronize()
    np.testing.assert_allclose(y.asnumpy(), np.log(data), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(x.grad.asnumpy(), 1 / data, rtol=1e-5, atol=1e-6)
    base = msa.tensor(data, device="npu", requires_grad=True)
    sampled = (base * 2).uniform_(1, 16)
    ms.runtime.synchronize()
    sampled.backward(msa.ones_like(sampled))
    ms.runtime.synchronize()
    np.testing.assert_array_equal(base.grad.asnumpy(), np.zeros_like(data))
