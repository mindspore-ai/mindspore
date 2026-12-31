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
"""System tests for Ascend AICPU LayerNormGradGrad FP32 mixed-precision accumulation."""

import numpy as np
import pytest
import mindspore as ms
from mindspore import nn, ops
from tests.mark_utils import arg_mark


class _LayerNormGradGradNet(nn.Cell):
    """Minimal Cell wrapper for static and dynamic-shape execution."""

    def __init__(self, begin_norm_axis=1, begin_params_axis=1):
        super().__init__()
        self.op = ops.auto_generate.LayerNormGradGrad(
            begin_norm_axis=begin_norm_axis,
            begin_params_axis=begin_params_axis,
        )

    def construct(self, *inputs):  # pylint: disable=arguments-differ
        return self.op(*inputs)


def _compute_stage0_ref(arrs, norm_axes):
    """Compute Stage 0 float64 intermediates (inv_std, x_hat, dy_gamma, sum1..sum4)."""
    inv_std = 1.0 / np.sqrt(arrs["var"])
    x_hat = (arrs["x"] - arrs["mean"]) * inv_std
    dy_gamma = arrs["dy"] * arrs["gamma"]
    sums = {
        "inv_std": inv_std,
        "x_hat": x_hat,
        "dy_gamma": dy_gamma,
        "sum1": np.mean(-inv_std * arrs["d_dx"], axis=norm_axes, keepdims=True),
        "sum2": np.mean(-x_hat * inv_std * arrs["d_dx"], axis=norm_axes, keepdims=True),
        "sum3": np.mean(dy_gamma, axis=norm_axes, keepdims=True),
        "sum4": np.mean(dy_gamma * x_hat, axis=norm_axes, keepdims=True),
    }
    return sums


def _compute_sopd_x_ref(arrs, st0, norm_axes):
    """Compute Stage 1 and sopd_x output in float64."""
    part_sum1 = st0["dy_gamma"] - st0["sum3"] - st0["x_hat"] * st0["sum4"]
    part_sum2 = (
        st0["dy_gamma"] * st0["sum2"]
        - st0["sum4"] * arrs["d_dx"] * st0["inv_std"]
        + arrs["dy"] * arrs["d_dg"]
    )
    sum5 = np.mean(arrs["d_dx"] * part_sum1, axis=norm_axes, keepdims=True)
    sum6 = np.mean((arrs["x"] - arrs["mean"]) * part_sum2, axis=norm_axes, keepdims=True)
    part3 = st0["inv_std"] * part_sum2
    sum7 = np.mean(-part3, axis=norm_axes, keepdims=True)
    return part3 - st0["x_hat"] * st0["inv_std"] * st0["inv_std"] * (sum5 + sum6) + sum7


def _layer_norm_grad_grad_fp64_ref(inputs, begin_norm_axis=1, begin_params_axis=1):
    """High-precision float64 analytical reference matching LayerNormGradGrad semantics."""
    names = ("x", "dy", "var", "mean", "gamma", "d_dx", "d_dg", "d_db")
    arrs = {name: val.astype(np.float64) for name, val in zip(names, inputs)}

    ndim = arrs["x"].ndim
    norm_axis = begin_norm_axis if begin_norm_axis >= 0 else begin_norm_axis + ndim
    params_axis = begin_params_axis if begin_params_axis >= 0 else begin_params_axis + ndim
    norm_axes = tuple(range(norm_axis, ndim))
    param_axes = tuple(range(0, params_axis))

    st0 = _compute_stage0_ref(arrs, norm_axes)
    sopd_x = _compute_sopd_x_ref(arrs, st0, norm_axes)
    sopd_dy = (
        arrs["gamma"] * (arrs["d_dx"] * st0["inv_std"] + st0["sum1"] + st0["x_hat"] * st0["sum2"])
        + st0["x_hat"] * arrs["d_dg"]
        + arrs["d_db"]
    )
    term_g = arrs["dy"] * (st0["x_hat"] * st0["sum2"] + st0["sum1"] + arrs["d_dx"] * st0["inv_std"])
    sopd_gamma = np.sum(term_g, axis=param_axes) if param_axes else term_g
    return sopd_x, sopd_dy, sopd_gamma


def _make_random_inputs(shape, dtype, seed=1032):
    """Build deterministic non-zero inputs activating all LayerNormGradGrad stages."""
    rng = np.random.default_rng(seed)
    norm_shape = shape[1:]
    reduce_axes = tuple(range(1, len(shape)))
    x = (rng.standard_normal(shape) * 0.5).astype(dtype)
    dy = (rng.standard_normal(shape) * 0.5).astype(dtype)
    mean = np.mean(x.astype(np.float64), axis=reduce_axes, keepdims=True).astype(dtype)
    variance = (np.var(x.astype(np.float64), axis=reduce_axes, keepdims=True) + 0.1).astype(dtype)
    gamma = (rng.standard_normal(norm_shape) * 0.5 + 1.0).astype(dtype)
    d_dx = (rng.standard_normal(shape) * 0.5).astype(dtype)
    d_dg = (rng.standard_normal(norm_shape) * 0.5).astype(dtype)
    d_db = (rng.standard_normal(norm_shape) * 0.5).astype(dtype)
    return (x, dy, variance, mean, gamma, d_dx, d_dg, d_db)


def _run_layer_norm_grad_grad(inputs, begin_norm_axis=1, begin_params_axis=1):
    """Execute LayerNormGradGrad primitive on Ascend."""
    net = _LayerNormGradGradNet(begin_norm_axis=begin_norm_axis, begin_params_axis=begin_params_axis)
    return net(*(ms.Tensor(arr) for arr in inputs))


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
@pytest.mark.parametrize('width', [128, 512, 4096, 65504, 65536])
def test_layer_norm_grad_grad_fp16_large_width_cancellation(mode, width):
    """
    Feature: Ascend AICPU LayerNormGradGrad FP32 mixed-precision accumulation.
    Description: Verify exact cancellation for float16 inputs at boundary widths including 4096 and 65536.
    Expectation: All three outputs match zero without float16 accumulation stagnation or +inf division overflow.
    """
    ms.set_context(mode=mode, device_target="Ascend")
    x = np.tile(np.array([-1.0, 1.0], dtype=np.float16), (1, width // 2))
    inputs = (
        x,
        np.zeros_like(x),
        np.ones((1, 1), dtype=np.float16),
        np.zeros((1, 1), dtype=np.float16),
        np.ones((width,), dtype=np.float16),
        np.full_like(x, 1.5),
        np.zeros((width,), dtype=np.float16),
        np.zeros((width,), dtype=np.float16),
    )

    outputs = _run_layer_norm_grad_grad(inputs)
    assert len(outputs) == 3
    for out, expected_shape in zip(outputs, (x.shape, x.shape, (width,))):
        out_np = out.asnumpy()
        assert out_np.shape == expected_shape
        assert out_np.dtype == np.float16
        assert np.all(np.isfinite(out_np))
        assert np.allclose(out_np, 0.0, atol=1e-4)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
@pytest.mark.parametrize('dtype', [np.float16, np.float32])
@pytest.mark.parametrize(
    'shape',
    [(2, 1), (2, 128), (2, 512), (2, 4096), (1, 65504), (1, 65536), (4096, 8), (2, 16, 256)],
)
def test_layer_norm_grad_grad_boundary_shapes_vs_fp64(mode, dtype, shape):
    """
    Feature: Ascend AICPU LayerNormGradGrad multi-stage FP32 mixed-precision accumulation.
    Description: Compare all three gradient outputs against a float64 reference across boundary inner and outer dims.
    Expectation: Outputs match the float64 reference within dtype precision bounds.
    """
    ms.set_context(mode=mode, device_target="Ascend")
    inputs = _make_random_inputs(shape, dtype)
    refs = _layer_norm_grad_grad_fp64_ref(inputs, begin_norm_axis=1, begin_params_axis=1)
    outputs = _run_layer_norm_grad_grad(inputs, begin_norm_axis=1, begin_params_axis=1)

    rtol, atol = (5e-3, 5e-3) if dtype == np.float16 else (1e-4, 1e-4)
    assert len(outputs) == 3
    for out, ref in zip(outputs, refs):
        out_np = out.asnumpy()
        assert out_np.shape == ref.shape
        assert out_np.dtype == dtype
        assert np.all(np.isfinite(out_np))
        assert np.allclose(out_np.astype(np.float64), ref, rtol=rtol, atol=atol)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
def test_layer_norm_grad_grad_fp16_small_variance(mode):
    """
    Feature: Ascend AICPU LayerNormGradGrad FP32 intermediate inv_std calculation.
    Description: Verify float16 computation remains finite and accurate when inv_std^2 exceeds FP16 max.
    Expectation: Outputs remain finite and match float64 reference.
    """
    ms.set_context(mode=mode, device_target="Ascend")
    rng = np.random.default_rng(2026)
    shape = (2, 128)
    inputs = (
        (rng.standard_normal(shape) * 1e-3).astype(np.float16),
        (rng.standard_normal(shape) * 1e-2).astype(np.float16),
        np.full((2, 1), 1e-5, dtype=np.float16),
        np.zeros((2, 1), dtype=np.float16),
        np.ones((128,), dtype=np.float16),
        (rng.standard_normal(shape) * 1e-2).astype(np.float16),
        (rng.standard_normal((128,)) * 1e-2).astype(np.float16),
        (rng.standard_normal((128,)) * 1e-2).astype(np.float16),
    )

    refs = _layer_norm_grad_grad_fp64_ref(inputs)
    outputs = _run_layer_norm_grad_grad(inputs)
    assert len(outputs) == 3
    for out, ref in zip(outputs, refs):
        out_np = out.asnumpy()
        assert out_np.shape == ref.shape
        assert out_np.dtype == np.float16
        assert np.all(np.isfinite(out_np))
        assert np.allclose(out_np.astype(np.float64), ref, rtol=1e-2, atol=1e-2)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
def test_layer_norm_grad_grad_fp16_dynamic_shape():
    """
    Feature: Ascend AICPU LayerNormGradGrad dynamic-shape FP16 precision.
    Description: Verify dynamic-shape Graph execution at width 4096 and 65536 matches float64 reference.
    Expectation: All three gradient outputs match float64 reference under dynamic-shape Graph compilation.
    """
    ms.set_context(mode=ms.GRAPH_MODE, device_target="Ascend")
    net = _LayerNormGradGradNet(begin_norm_axis=1, begin_params_axis=1)
    dyn_2d = ms.Tensor(shape=[None, None], dtype=ms.float16)
    dyn_1d = ms.Tensor(shape=[None], dtype=ms.float16)
    net.set_inputs(dyn_2d, dyn_2d, dyn_2d, dyn_2d, dyn_1d, dyn_2d, dyn_1d, dyn_1d)

    for shape in ((2, 4096), (1, 65536)):
        inputs = _make_random_inputs(shape, np.float16, seed=shape[1])
        refs = _layer_norm_grad_grad_fp64_ref(inputs)
        outputs = net(*(ms.Tensor(arr) for arr in inputs))
        assert len(outputs) == 3
        for out, ref in zip(outputs, refs):
            out_np = out.asnumpy()
            assert out_np.shape == ref.shape
            assert out_np.dtype == np.float16
            assert np.all(np.isfinite(out_np))
            assert np.allclose(out_np.astype(np.float64), ref, rtol=5e-3, atol=5e-3)
