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
"""Normal ST for the dedicated Ascend rotary position embedding forward and backward APIs."""
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor
from mindspore._c_expression import MSContext
from mindspore.mint.npu import npu_rotary_mul, npu_rotary_mul_backward
from tests.mark_utils import arg_mark

ALL_MODES = ("half", "interleave", "quarter", "interleave-half")
A5_MODES = ("quarter", "interleave-half")


@pytest.fixture(autouse=True)
def pynative_context():
    """Select the execution mode supported by the public APIs."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")


def is_ascend950():
    return "ascend950" in MSContext.get_instance().get_ascend_soc_version().lower()


def rotate(x, mode):
    """Apply the documented rotation matrix to the last dimension."""
    if mode == "half":
        x1, x2 = np.split(x, 2, axis=-1)
        return np.concatenate((-x2, x1), axis=-1)
    if mode == "interleave":
        x1, x2 = x[..., ::2], x[..., 1::2]
        return np.stack((-x2, x1), axis=-1).reshape(x.shape)
    if mode == "quarter":
        q = x.shape[-1] // 4
        x1, x2, x3, x4 = np.split(x, (q, 2 * q, 3 * q), axis=-1)
        return np.concatenate((-x2, x1, -x4, x3), axis=-1)
    if mode == "interleave-half":
        x1, x2 = x[..., ::2], x[..., 1::2]
        return np.concatenate((-x2, x1), axis=-1)
    raise ValueError(mode)


def reference_forward(x, r1, r2, mode):
    if mode == "interleave-half":
        x1, x2 = x[..., ::2], x[..., 1::2]
        part1 = np.concatenate((x1, x2), axis=-1)
        part2 = np.concatenate((-x2, x1), axis=-1)
        return part1 * r1 + part2 * r2
    return x * r1 + rotate(x, mode) * r2


def reduce_to_shape(gradient, shape):
    axes = tuple(i for i, dim in enumerate(shape) if dim == 1 and gradient.shape[i] != 1)
    return gradient.sum(axis=axes, keepdims=True) if axes else gradient


def reference_backward(x, r1, r2, dout, mode):
    u = r1 * dout
    v = r2 * dout
    if mode != "interleave-half":
        return u - rotate(v, mode), reduce_to_shape(dout * x, r1.shape), \
            reduce_to_shape(dout * rotate(x, mode), r2.shape)
    half = x.shape[-1] // 2
    dx = np.empty_like(x)
    dx[..., 0::2] = u[..., :half] + v[..., half:]
    dx[..., 1::2] = u[..., half:] - v[..., :half]
    part1 = np.concatenate((x[..., 0::2], x[..., 1::2]), axis=-1)
    part2 = np.concatenate((-x[..., 1::2], x[..., 0::2]), axis=-1)
    return dx, reduce_to_shape(dout * part1, r1.shape), reduce_to_shape(dout * part2, r2.shape)


def make_numpy(shape, r_shape, dtype, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, shape).astype(dtype)
    r1 = rng.uniform(-1.0, 1.0, r_shape).astype(dtype)
    r2 = rng.uniform(-1.0, 1.0, r_shape).astype(dtype)
    return x, r1, r2


def tolerance(dtype):
    if dtype == np.float32:
        return 1e-5, 1e-6
    if dtype == np.float16:
        return 3e-3, 3e-4
    return 1e-2, 1e-2


def skip_unless_a5_mode(mode):
    if mode in A5_MODES and not is_ascend950():
        pytest.skip(f"rotary_mode {mode} is supported by Ascend 950 products only")


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("shape,r_shape", [((2, 2, 5, 64), (1, 2, 1, 64)), ((2, 5, 64), (2, 1, 64))])
@pytest.mark.parametrize("np_dtype", [np.float32, np.float16])
def test_npu_rotary_mul_forward_backward(mode, shape, r_shape, np_dtype):
    """
    Feature: mint.npu.npu_rotary_mul and mint.npu.npu_rotary_mul_backward.
    Description: Check 3-D/4-D inputs, broadcast coefficients, autograd and the explicit backward.
    Expectation: Forward and all three gradients match the documented reference formulas.
    """
    skip_unless_a5_mode(mode)
    ms_dtype = ms.float32 if np_dtype == np.float32 else ms.float16
    x_np, r1_np, r2_np = make_numpy(shape, r_shape, np_dtype)
    dout_np = np.random.default_rng(7).uniform(-1.0, 1.0, shape).astype(np_dtype)
    x, r1, r2 = Tensor(x_np, ms_dtype), Tensor(r1_np, ms_dtype), Tensor(r2_np, ms_dtype)
    dout = Tensor(dout_np, ms_dtype)

    out = npu_rotary_mul(x, r1, r2, rotary_mode=mode)
    expected = reference_forward(x_np.astype(np.float32), r1_np.astype(np.float32), r2_np.astype(np.float32), mode)
    rtol, atol = tolerance(np_dtype)
    assert out.shape == x.shape and out.dtype == ms_dtype
    np.testing.assert_allclose(out.astype(ms.float32).asnumpy(), expected, rtol=rtol, atol=atol)

    explicit = npu_rotary_mul_backward(dout, x, r1, r2, rotary_mode=mode)
    expected_bwd = reference_backward(x_np.astype(np.float32), r1_np.astype(np.float32),
                                      r2_np.astype(np.float32), dout_np.astype(np.float32), mode)
    assert len(explicit) == 3
    assert explicit[0].shape == x.shape and explicit[0].dtype == ms_dtype
    assert explicit[1].shape == r1.shape and explicit[1].dtype == ms_dtype
    assert explicit[2].shape == r2.shape and explicit[2].dtype == ms_dtype
    for result, expected_value in zip(explicit, expected_bwd):
        np.testing.assert_allclose(result.astype(ms.float32).asnumpy(), expected_value, rtol=rtol, atol=atol)

    def forward_with_grad(input_x, input_r1, input_r2):
        return npu_rotary_mul(input_x, input_r1, input_r2, rotary_mode=mode).sum()

    automatic = ms.grad(forward_with_grad, grad_position=(0, 1, 2))(x, r1, r2)
    expected_auto = reference_backward(
        x_np.astype(np.float32), r1_np.astype(np.float32), r2_np.astype(np.float32),
        np.ones(shape, np.float32), mode)
    assert automatic[0].dtype == ms_dtype and automatic[1].dtype == ms_dtype and automatic[2].dtype == ms_dtype
    for result, expected_value in zip(automatic, expected_auto):
        np.testing.assert_allclose(result.astype(ms.float32).asnumpy(), expected_value, rtol=rtol, atol=atol)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
@pytest.mark.parametrize("mode", ("half", "interleave"))
@pytest.mark.parametrize("ms_dtype,np_dtype", [(ms.float16, np.float16), (ms.bfloat16, "bf16")])
def test_npu_rotary_mul_bf16(mode, ms_dtype, np_dtype):
    """
    Feature: bfloat16 support.
    Description: Run forward, autograd and explicit backward with bfloat16 inputs.
    Expectation: Metadata and values match the reference within bfloat16 tolerance.
    """
    x_np, r1_np, r2_np = make_numpy((2, 2, 5, 64), (1, 2, 1, 64), np.float32, seed=11)
    x, r1, r2 = Tensor(x_np, ms_dtype), Tensor(r1_np, ms_dtype), Tensor(r2_np, ms_dtype)
    dout_np = np.random.default_rng(13).uniform(-1.0, 1.0, (2, 2, 5, 64)).astype(np.float32)
    # The operator sees the quantized low-precision inputs, so the reference must be computed
    # from those same rounded values instead of the unrounded float32 seeds.
    if np_dtype == np.float16:
        ref_x = x_np.astype(np.float16).astype(np.float32)
        ref_r1 = r1_np.astype(np.float16).astype(np.float32)
        ref_r2 = r2_np.astype(np.float16).astype(np.float32)
        ref_dout = dout_np.astype(np.float16).astype(np.float32)
    else:
        ref_x, ref_r1, ref_r2, ref_dout = x_np, r1_np, r2_np, dout_np
    out = npu_rotary_mul(x, r1, r2, rotary_mode=mode)
    expected = reference_forward(ref_x, ref_r1, ref_r2, mode)
    rtol, atol = tolerance(np.float16 if np_dtype != "bf16" else "bf16")
    assert out.dtype == ms_dtype and out.shape == x.shape
    np.testing.assert_allclose(out.astype(ms.float32).asnumpy(), expected, rtol=rtol, atol=atol)

    dout = Tensor(dout_np, ms_dtype)
    explicit = npu_rotary_mul_backward(dout, x, r1, r2, rotary_mode=mode)
    expected_bwd = reference_backward(ref_x, ref_r1, ref_r2, ref_dout, mode)
    for result, expected_value in zip(explicit, expected_bwd):
        np.testing.assert_allclose(result.astype(ms.float32).asnumpy(), expected_value, rtol=rtol, atol=atol)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
@pytest.mark.parametrize("mode", ("half", "interleave"))
def test_npu_rotary_mul_mixed_dtype(mode):
    """
    Feature: mixed coefficient dtype.
    Description: Forward with float16 input and float32 coefficients; check output and gradient dtypes.
    Expectation: Forward and explicit backward follow the fixed input dtype contract; autograd casts
        coefficient gradients back to float32.
    """
    x_np, r1_np, r2_np = make_numpy((2, 2, 5, 64), (1, 2, 1, 64), np.float32, seed=17)
    x = Tensor(x_np.astype(np.float16), ms.float16)
    r1, r2 = Tensor(r1_np, ms.float32), Tensor(r2_np, ms.float32)
    out = npu_rotary_mul(x, r1, r2, rotary_mode=mode)
    assert out.dtype == ms.float16 and out.shape == x.shape
    cast_x = x_np.astype(np.float16).astype(np.float32)
    cast_r1 = r1_np.astype(np.float16).astype(np.float32)
    cast_r2 = r2_np.astype(np.float16).astype(np.float32)
    expected = reference_forward(cast_x, cast_r1, cast_r2, mode)
    rtol, atol = tolerance(np.float16)
    np.testing.assert_allclose(out.astype(ms.float32).asnumpy(), expected, rtol=rtol, atol=atol)

    dout_np = np.random.default_rng(19).uniform(-1.0, 1.0, (2, 2, 5, 64)).astype(np.float16)
    explicit = npu_rotary_mul_backward(Tensor(dout_np, ms.float16), x, r1, r2, rotary_mode=mode)
    assert explicit[0].dtype == ms.float16 and explicit[1].dtype == ms.float16 and explicit[2].dtype == ms.float16

    def forward_sum(input_x, input_r1, input_r2):
        return npu_rotary_mul(input_x, input_r1, input_r2, rotary_mode=mode).sum()

    grads = ms.grad(forward_sum, grad_position=(0, 1, 2))(x, r1, r2)
    assert grads[0].dtype == ms.float16
    assert grads[1].dtype == ms.float32 and grads[2].dtype == ms.float32


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
def test_npu_rotary_mul_empty_input():
    """
    Feature: empty input tensor.
    Description: Run forward with an empty input tensor.
    Expectation: The output keeps the empty input shape.
    """
    x = Tensor(np.empty((0, 4, 5, 8), np.float32), ms.float32)
    r1 = Tensor(np.ones((1, 4, 1, 8), np.float32), ms.float32)
    r2 = Tensor(np.ones((1, 4, 1, 8), np.float32), ms.float32)
    out = npu_rotary_mul(x, r1, r2)
    assert out.shape == x.shape and out.dtype == ms.float32


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
def test_npu_rotary_mul_contract_errors():
    """
    Feature: public contract rejection.
    Description: Check invalid rotary mode, float64 dtype, 2-D input and rotate on Ascend 950.
    Expectation: The public API rejects each unsupported input before returning a result.
    """
    x = Tensor(np.ones((2, 2, 5, 8), np.float32), ms.float32)
    r1 = Tensor(np.ones((1, 2, 1, 8), np.float32), ms.float32)
    r2 = Tensor(np.ones((1, 2, 1, 8), np.float32), ms.float32)
    with pytest.raises(ValueError, match="rotary_mode"):
        npu_rotary_mul(x, r1, r2, rotary_mode="bogus")
        ms.runtime.synchronize()

    with pytest.raises(TypeError, match="float16, bfloat16 or float32"):
        npu_rotary_mul(Tensor(np.ones((2, 2, 5, 8), np.float64), ms.float64), r1, r2)
        ms.runtime.synchronize()

    flat = Tensor(np.ones((4, 8), np.float32), ms.float32)
    with pytest.raises(ValueError, match="3 or 4 dimensional"):
        npu_rotary_mul(flat, Tensor(np.ones((1, 8), np.float32), ms.float32),
                       Tensor(np.ones((1, 8), np.float32), ms.float32))
        ms.runtime.synchronize()

    if is_ascend950():
        rotate_mask = Tensor(np.eye(8, dtype=np.float32), ms.float32)
        with pytest.raises(ValueError, match="rotate"):
            npu_rotary_mul(x, r1, r2, rotary_mode="half", rotate=rotate_mask)
            ms.runtime.synchronize()
