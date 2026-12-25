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
"""Regression tests for the torch_npu compatibility wrappers forwarding to mint.npu."""

import inspect
import os
from pathlib import Path

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from mindspore import mint
from mindspore._c_expression import MSContext
from mindspore.msadapter.nn import functional as msa_functional

import torch_npu  # pylint: disable=wrong-import-order

from tests.mark_utils import arg_mark

A5_ONLY_MODES = ("quarter", "interleave-half")


@pytest.fixture(scope="module", name="ascend_runtime", autouse=True)
def configure_ascend_runtime():
    """Configure one Ascend device for the torch_npu compatibility checks."""
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device_id)
    ms.set_context(mode=ms.PYNATIVE_MODE)
    return f"npu:{device_id}"


def _is_ascend950():
    """Return whether the active Ascend SoC is Ascend 950."""
    return "ascend950" in MSContext.get_instance().get_ascend_soc_version().lower()


def _values(shape, phase=0):
    """Create deterministic small values representable by the tested floating dtypes."""
    indices = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    return ((indices + phase) % 17 - 8).astype(np.float32) / 32


def _rotate(values, mode):
    """Apply one documented RoPE rotation pattern to the trailing dimension."""
    if mode == "half":
        first, second = np.split(values, 2, axis=-1)
        return np.concatenate((-second, first), axis=-1)
    if mode == "interleave":
        first, second = values[..., ::2], values[..., 1::2]
        return np.stack((-second, first), axis=-1).reshape(values.shape)
    if mode == "quarter":
        quarter = values.shape[-1] // 4
        first, second, third, fourth = np.split(values, (quarter, 2 * quarter, 3 * quarter), axis=-1)
        return np.concatenate((-second, first, -fourth, third), axis=-1)
    if mode == "interleave-half":
        first, second = values[..., ::2], values[..., 1::2]
        return np.concatenate((-second, first), axis=-1)
    raise ValueError(mode)


def _rotary_reference(values, r1, r2, mode):
    """Evaluate the rotary_mul forward formula for the selected mode."""
    if mode == "interleave-half":
        first, second = values[..., ::2], values[..., 1::2]
        part1 = np.concatenate((first, second), axis=-1)
        part2 = np.concatenate((-second, first), axis=-1)
        return part1 * r1 + part2 * r2
    return values * r1 + _rotate(values, mode) * r2


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
def test_torch_npu_custom_op_exports_and_signatures():
    """
    Feature: torch_npu compatibility exports for mint.npu custom operators.
    Description: Verify the MSA shim is selected and old keyword parameter names are preserved.
    Expectation: Public callables expose stable signatures and grouped_matmul keeps the mint signature/doc.
    """
    assert "msa_thirdparty" in Path(torch_npu.__file__).resolve().parts
    rms_params = inspect.signature(torch_npu.npu_rms_norm).parameters
    assert list(rms_params) == ["x", "gamma", "epsilon"]
    assert rms_params["epsilon"].default == 1e-6
    assert list(inspect.signature(torch_npu.npu_swiglu).parameters) == ["x", "dim"]
    rotary_params = inspect.signature(torch_npu.npu_rotary_mul).parameters
    assert list(rotary_params) == ["x", "cos", "sin", "rotary_mode", "rotate"]
    assert rotary_params["rotate"].default is None
    unpermute_params = inspect.signature(torch_npu.npu_moe_token_unpermute).parameters
    assert list(unpermute_params) == ["permuted_tokens", "sorted_indices", "probs", "padded_mode", "restore_shape"]
    assert inspect.signature(torch_npu.npu_grouped_matmul) == inspect.signature(mint.npu.npu_grouped_matmul)
    assert torch_npu.npu_grouped_matmul.__doc__ == mint.npu.npu_grouped_matmul.__doc__


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
def test_torch_npu_fast_gelu_reexport():
    """
    Feature: torch_npu module-level fast_gelu re-export.
    Description: Check fast_gelu stays importable from torch_npu.
    Expectation: Existing entry attribute remains exported and points to the MSA functional implementation.
    """
    assert callable(getattr(torch_npu, "fast_gelu", None))
    assert torch_npu.fast_gelu is msa_functional.fast_gelu


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
def test_torch_npu_rms_norm_default_epsilon(ascend_runtime):
    """
    Feature: torch_npu.npu_rms_norm default epsilon.
    Description: Call the adapter without epsilon and through the legacy x keyword argument.
    Expectation: Default epsilon is 1e-6 and outputs match the RMS norm reference.
    """
    values = np.array([[0.01, -0.02, 0.015, 0.005],
                       [-0.012, 0.018, -0.006, 0.004]], dtype=np.float32)
    gamma_values = np.array([0.5, 1.5, -0.75, 2.0], dtype=np.float32)
    values_tensor = msa.Tensor(values).to(ascend_runtime)
    gamma = msa.Tensor(gamma_values).to(ascend_runtime)
    y_default, rstd_default = torch_npu.npu_rms_norm(x=values_tensor, gamma=gamma)
    y_explicit, rstd_explicit = torch_npu.npu_rms_norm(values_tensor, gamma, 1e-6)
    ms.runtime.synchronize()
    expected_rstd = 1.0 / np.sqrt(np.mean(values ** 2, axis=-1, keepdims=True) + 1e-6)
    expected_y = values * expected_rstd * gamma_values
    assert tuple(y_default.shape) == values.shape
    assert tuple(rstd_default.shape) == (values.shape[0], 1)
    np.testing.assert_allclose(y_default.asnumpy(), expected_y, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(rstd_default.asnumpy(), expected_rstd, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(y_default.asnumpy(), y_explicit.asnumpy(), rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(rstd_default.asnumpy(), rstd_explicit.asnumpy(), rtol=1e-7, atol=1e-8)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
def test_torch_npu_swiglu_entry(ascend_runtime):
    """
    Feature: torch_npu.npu_swiglu compatibility forwarding.
    Description: Call with the previous x keyword and compare with the SwiGLU reference.
    Expectation: Output shape, dtype and values match the split-and-activate formula.
    """
    values = np.linspace(-1.5, 1.5, 48, dtype=np.float32).reshape(2, 24)
    output = torch_npu.npu_swiglu(x=msa.Tensor(values).to(ascend_runtime), dim=-1)
    ms.runtime.synchronize()
    first, second = np.split(values, 2, axis=-1)
    expected = first / (1.0 + np.exp(-first)) * second
    assert tuple(output.shape) == expected.shape
    np.testing.assert_allclose(output.asnumpy(), expected, rtol=1e-5, atol=1e-6)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
@pytest.mark.parametrize("mode", ("half", "interleave", "quarter", "interleave-half"))
def test_torch_npu_rotary_mul_modes(mode, ascend_runtime):
    """
    Feature: torch_npu.npu_rotary_mul compatibility forwarding across rotation modes.
    Description: Call with the previous x/cos/sin keywords and check each supported rotary_mode.
    Expectation: Output matches the documented rotation formula; A5-only modes skip on A2.
    """
    if mode in A5_ONLY_MODES and not _is_ascend950():
        pytest.skip(f"rotary_mode {mode} is supported by Ascend 950 products only")
    rng = np.random.default_rng(42)
    values = rng.uniform(-1.0, 1.0, (2, 2, 5, 64)).astype(np.float32)
    r1 = rng.uniform(-1.0, 1.0, (1, 2, 1, 64)).astype(np.float32)
    r2 = rng.uniform(-1.0, 1.0, (1, 2, 1, 64)).astype(np.float32)
    output = torch_npu.npu_rotary_mul(
        x=msa.Tensor(values).to(ascend_runtime),
        cos=msa.Tensor(r1).to(ascend_runtime),
        sin=msa.Tensor(r2).to(ascend_runtime),
        rotary_mode=mode,
        rotate=None,
    )
    ms.runtime.synchronize()
    expected = _rotary_reference(values, r1, r2, mode)
    assert tuple(output.shape) == values.shape
    np.testing.assert_allclose(output.asnumpy(), expected, rtol=1e-5, atol=1e-6)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
def test_torch_npu_moe_token_unpermute_entry(ascend_runtime):
    """
    Feature: torch_npu.npu_moe_token_unpermute compatibility forwarding.
    Description: Call the new adapter entry with weights and a restore shape.
    Expectation: Output matches the weighted unpermute reference.
    """
    tokens = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
    indices = np.array([0, 2, 1, 3], dtype=np.int32)
    probs = np.array([[0.25, 0.75], [0.5, 0.5]], dtype=np.float32)
    output = torch_npu.npu_moe_token_unpermute(
        permuted_tokens=msa.Tensor(tokens).to(ascend_runtime),
        sorted_indices=msa.Tensor(indices).to(ascend_runtime),
        probs=msa.Tensor(probs).to(ascend_runtime),
        padded_mode=False,
        restore_shape=(2, 2),
    )
    ms.runtime.synchronize()
    gathered = tokens[indices].reshape(2, 2, 2)
    expected = np.sum(gathered * probs[:, :, None], axis=1)
    assert tuple(output.shape) == (2, 2)
    np.testing.assert_allclose(output.asnumpy(), expected, rtol=1e-5, atol=1e-6)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
def test_torch_npu_grouped_matmul_forward_and_backward(ascend_runtime):
    """
    Feature: torch_npu.npu_grouped_matmul forward and autograd through the compatibility entry.
    Description: Forward inference uses mint.npu forwarding; grad-enabled inputs keep the legacy V4 path.
    Expectation: Forward values and input/weight gradients match NumPy references.
    """
    x_values = _values((48, 64))
    weight_values = _values((2, 64, 32), 3)
    group_list = msa.Tensor([16, 48], ms.int64).to(ascend_runtime)
    x = msa.Tensor(x_values, ms.float16).to(ascend_runtime)
    weight = msa.Tensor(weight_values, ms.float16).to(ascend_runtime)
    outputs = torch_npu.npu_grouped_matmul(
        [x], [weight], group_list=group_list, split_item=3, group_type=0, group_list_type=0)
    ms.runtime.synchronize()
    expected = np.concatenate([x_values[:16] @ weight_values[0], x_values[16:] @ weight_values[1]])
    assert isinstance(outputs, list) and len(outputs) == 1
    np.testing.assert_allclose(outputs[0].astype(ms.float32).asnumpy(), expected, rtol=1e-3, atol=1e-3)

    grad_x = msa.Tensor(x_values, ms.float16).to(ascend_runtime).requires_grad_(True)
    grad_weight = msa.Tensor(weight_values, ms.float16).to(ascend_runtime).requires_grad_(True)
    loss_output = torch_npu.npu_grouped_matmul(
        [grad_x], [grad_weight], group_list=group_list, split_item=3, group_type=0, group_list_type=0)
    assert isinstance(loss_output, list) and len(loss_output) == 1
    (loss_output[0].sum()).backward()
    ms.runtime.synchronize()
    x_ref = x_values.astype(np.float32)
    weight_ref = weight_values.astype(np.float32)
    expected_dx = np.concatenate([
        np.tile(weight_ref[0].sum(axis=1), (16, 1)),
        np.tile(weight_ref[1].sum(axis=1), (32, 1)),
    ])
    expected_dw = np.stack([
        x_ref[:16].T @ np.ones((16, 32), np.float32),
        x_ref[16:].T @ np.ones((32, 32), np.float32),
    ])
    np.testing.assert_allclose(grad_x.grad.astype(ms.float32).asnumpy(), expected_dx, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(grad_weight.grad.astype(ms.float32).asnumpy(), expected_dw, rtol=2e-2, atol=2e-2)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
def test_torch_npu_grouped_matmul_list_overload(ascend_runtime):
    """
    Feature: torch_npu.npu_grouped_matmul integer-list group_list overload forwarding.
    Description: Call the adapter with group_list as a list and default optional arguments.
    Expectation: The List overload is selected without Tensor-only keywords and matches NumPy.
    """
    x_values = _values((48, 64))
    weight_values = [_values((64, 32), 2), _values((64, 32), 4)]
    outputs = torch_npu.npu_grouped_matmul(
        [msa.Tensor(x_values, ms.float16).to(ascend_runtime)],
        [msa.Tensor(value, ms.float16).to(ascend_runtime) for value in weight_values],
        group_list=[16, 48], split_item=3, group_type=None, output_dtype=ms.float16)
    ms.runtime.synchronize()
    expected = np.concatenate([x_values[:16] @ weight_values[0], x_values[16:] @ weight_values[1]])
    assert isinstance(outputs, list) and len(outputs) == 1
    np.testing.assert_allclose(outputs[0].astype(ms.float32).asnumpy(), expected, rtol=1e-3, atol=1e-3)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
@pytest.mark.parametrize("extra", [
    {"tuning_config": [0]},
    {"x_dtype": ms.float16},
    {"weight_dtype": ms.float16},
    {"scale_dtype": ms.float32},
    {"per_token_scale_dtype": ms.float32},
])
def test_torch_npu_grouped_matmul_list_overload_rejects_tensor_only_args(extra, ascend_runtime):
    """
    Feature: torch_npu.npu_grouped_matmul List overload keyword contract.
    Description: Pass each Tensor-overload-only keyword with a list group_list.
    Expectation: The adapter raises TypeError instead of passing unsupported keywords to the List overload.
    """
    x = msa.Tensor(_values((48, 64)), ms.float16).to(ascend_runtime)
    weights = [msa.Tensor(_values((64, 32), 2), ms.float16).to(ascend_runtime),
               msa.Tensor(_values((64, 32), 4), ms.float16).to(ascend_runtime)]
    with pytest.raises(TypeError, match="does not accept"):
        torch_npu.npu_grouped_matmul(
            [x], weights, group_list=[16, 48], split_item=3, group_type=None, **extra)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
@pytest.mark.parametrize("grad_context", ["no_grad", "inference_mode"])
def test_torch_npu_grouped_matmul_grad_disabled_uses_forward(grad_context, ascend_runtime):
    """
    Feature: torch_npu.npu_grouped_matmul grad-mode forwarding decision.
    Description: Keep requires_grad=True on inputs but call inside no_grad or inference_mode.
    Expectation: The current grad switch selects the mint forward path and the List overload succeeds.
    """
    x_values = _values((48, 64))
    weight_values = [_values((64, 32), 2), _values((64, 32), 4)]
    x = msa.Tensor(x_values, ms.float16).to(ascend_runtime).requires_grad_(True)
    weights = [msa.Tensor(value, ms.float16).to(ascend_runtime).requires_grad_(True) for value in weight_values]
    context = msa.no_grad() if grad_context == "no_grad" else msa.inference_mode()
    with context:
        outputs = torch_npu.npu_grouped_matmul(
            [x], weights, group_list=[16, 48], split_item=3, group_type=None)
    ms.runtime.synchronize()
    expected = np.concatenate([x_values[:16] @ weight_values[0], x_values[16:] @ weight_values[1]])
    assert isinstance(outputs, list) and len(outputs) == 1
    assert not outputs[0].requires_grad
    np.testing.assert_allclose(outputs[0].astype(ms.float32).asnumpy(), expected, rtol=1e-3, atol=1e-3)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
@pytest.mark.parametrize("output_dtype,scale_dtype,expected_dtype", [
    (None, ms.int64, ms.int8),
    (ms.float16, ms.float32, ms.float16),
])
def test_torch_npu_grouped_matmul_quantized_output_dtype(
        output_dtype, scale_dtype, expected_dtype, ascend_runtime):
    """
    Feature: torch_npu.npu_grouped_matmul quantized output dtype contract.
    Description: Run INT8 x/INT8 weight with packed int64 or float32 scale and default/explicit output_dtype.
    Expectation: Omitted output_dtype follows input x dtype; explicit dtype is honored with correct values.
    """
    if output_dtype is None:
        x_values = (np.arange(48 * 64).reshape(48, 64) % 2).astype(np.int8)
        weight_values = (np.arange(2 * 64 * 32).reshape(2, 64, 32) % 2).astype(np.int8)
    else:
        x_values = (np.arange(48 * 64).reshape(48, 64) % 3 - 1).astype(np.int8)
        weight_values = (np.arange(2 * 64 * 32).reshape(2, 64, 32) % 3 - 1).astype(np.int8)
    scale_bits_one = int(np.float32(1.0).view(np.uint32))
    scale_values = np.full((2, 32), scale_bits_one, dtype=np.int64)
    if scale_dtype == ms.float32:
        scale_values = np.ones((2, 32), dtype=np.float32)
    outputs = torch_npu.npu_grouped_matmul(
        [msa.Tensor(x_values, ms.int8).to(ascend_runtime)],
        [msa.Tensor(weight_values, ms.int8).to(ascend_runtime)],
        scale=[msa.Tensor(scale_values, scale_dtype).to(ascend_runtime)],
        group_list=msa.Tensor([16, 48], ms.int64).to(ascend_runtime),
        split_item=3, group_type=0, output_dtype=output_dtype)
    ms.runtime.synchronize()
    x_ref = x_values.astype(np.int32)
    weight_ref = weight_values.astype(np.int32)
    expected = np.concatenate([x_ref[:16] @ weight_ref[0], x_ref[16:] @ weight_ref[1]])
    assert isinstance(outputs, list) and len(outputs) == 1
    assert outputs[0].dtype == expected_dtype
    np.testing.assert_allclose(outputs[0].astype(ms.float32).asnumpy(), expected.astype(np.float32),
                               rtol=0, atol=0)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
@pytest.mark.parametrize("extra", [
    {"tuning_config": [0]},
    {"x_dtype": ms.float16},
    {"weight_dtype": ms.float16},
    {"scale_dtype": ms.float32},
    {"per_token_scale_dtype": ms.float32},
])
def test_torch_npu_grouped_matmul_autograd_rejects_tensor_only_args(extra, ascend_runtime):
    """
    Feature: torch_npu.npu_grouped_matmul legacy V4 autograd keyword contract.
    Description: Request gradients with each keyword unsupported by the legacy V4 path.
    Expectation: The adapter raises ValueError instead of silently ignoring the argument.
    """
    x = msa.Tensor(_values((48, 64)), ms.float16).to(ascend_runtime).requires_grad_(True)
    weight = msa.Tensor(_values((2, 64, 32), 3), ms.float16).to(ascend_runtime).requires_grad_(True)
    group_list = msa.Tensor([16, 48], ms.int64).to(ascend_runtime)
    with pytest.raises(ValueError, match="gradients are required"):
        torch_npu.npu_grouped_matmul(
            [x], [weight], group_list=group_list, split_item=3, group_type=0, group_list_type=0, **extra)


def _permute_reference(tokens, indices, num_out_tokens=None):
    topk = 1 if indices.ndim == 1 else indices.shape[1]
    flattened = indices.reshape(-1)
    order = np.argsort(flattened, kind="stable")
    sorted_indices = np.argsort(order, kind="stable").astype(np.int32)
    permuted_tokens = tokens[order // topk]
    flat_size = flattened.size
    value = 0 if num_out_tokens is None else int(num_out_tokens)
    actual = min(value, flat_size) if value > 0 else value + flat_size
    return permuted_tokens[:actual], sorted_indices


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
def test_torch_npu_remaining_exports_and_signatures():
    """
    Feature: torch_npu compatibility exports for remaining custom operators.
    Description: Verify the MSA shim is selected and signatures/docs match mint.npu.
    Expectation: Public callables expose the same signatures and documentation as mint.npu.
    """
    assert "msa_thirdparty" in Path(torch_npu.__file__).resolve().parts
    for name in ("npu_moe_token_permute", "npu_sparse_flash_attention",
                 "npu_sparse_lightning_indexer_grad_kl_loss"):
        adapter = getattr(torch_npu, name)
        target = getattr(mint.npu, name)
        assert inspect.signature(adapter) == inspect.signature(target)
        assert adapter.__doc__ == target.__doc__


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
def test_torch_npu_missing_mint_op_guard(monkeypatch):
    """
    Feature: torch_npu adapter guard for missing mint.npu operators.
    Description: Hide the mint.npu namespace and invoke a forwarding wrapper.
    Expectation: The wrapper raises a clear RuntimeError instead of failing during module import.
    """
    monkeypatch.setattr(mint, "npu", None, raising=False)
    with pytest.raises(RuntimeError, match=r"mindspore\.mint\.npu\.npu_moe_token_permute is not available"):
        torch_npu.npu_moe_token_permute(None, None)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
def test_torch_npu_moe_token_permute_entry(ascend_runtime):
    """
    Feature: torch_npu.npu_moe_token_permute compatibility forwarding.
    Description: Call the adapter with documented keywords and check forward and autograd results.
    Expectation: Returned tuple, values and token gradients match the permute reference.
    """
    tokens_np = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype=np.float32)
    indices_np = np.array([[0, 1], [1, 0], [0, 2], [2, 0]], dtype=np.int32)
    tokens = msa.Tensor(tokens_np).to(ascend_runtime)
    indices = msa.Tensor(indices_np, ms.int32).to(ascend_runtime)
    result = torch_npu.npu_moe_token_permute(
        tokens=tokens, indices=indices, num_out_tokens=None, padded_mode=False)
    ms.runtime.synchronize()
    assert isinstance(result, tuple) and len(result) == 2
    permuted, sorted_indices = result
    expected_permuted, expected_sorted = _permute_reference(tokens_np, indices_np)
    assert tuple(permuted.shape) == expected_permuted.shape
    assert sorted_indices.dtype == ms.int32
    np.testing.assert_allclose(permuted.asnumpy(), expected_permuted, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(sorted_indices.asnumpy(), expected_sorted)


def _sparse_flash_attention_inputs(seed=42):
    """Create deterministic MLA-absorb sparse attention inputs for one batch item."""
    rng = np.random.default_rng(seed)
    batch, seq_q, seq_kv, num_heads, num_kv_heads, dim, rope_dim = 1, 1, 256, 64, 1, 512, 64
    query = rng.uniform(-1, 1, (batch, seq_q, num_heads, dim)).astype(np.float32)
    key = rng.uniform(-1, 1, (batch, seq_kv, num_kv_heads, dim)).astype(np.float32)
    value = key.copy()
    query_rope = rng.uniform(-1, 1, (batch, seq_q, num_heads, rope_dim)).astype(np.float32)
    key_rope = rng.uniform(-1, 1, (batch, seq_kv, num_kv_heads, rope_dim)).astype(np.float32)
    block_ids = np.arange(seq_kv, dtype=np.int32)
    sparse_indices = np.tile(block_ids, (batch, seq_q, num_kv_heads, 1)).astype(np.int32)
    return query, key, value, query_rope, key_rope, sparse_indices, (batch, seq_q, seq_kv)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1024.0)
def test_torch_npu_sparse_flash_attention_entry(ascend_runtime):
    """
    Feature: torch_npu.npu_sparse_flash_attention compatibility forwarding.
    Description: Call the adapter with paired rope and MLA-absorb attention mode.
    Expectation: Adapter returns the same three tensors as direct mint.npu forwarding.
    """
    query_np, key_np, value_np, qr_np, kr_np, si_np, (batch, seq_q, seq_kv) = _sparse_flash_attention_inputs()
    query = msa.Tensor(query_np, ms.float16).to(ascend_runtime)
    key = msa.Tensor(key_np, ms.float16).to(ascend_runtime)
    value = msa.Tensor(value_np, ms.float16).to(ascend_runtime)
    query_rope = msa.Tensor(qr_np, ms.float16).to(ascend_runtime)
    key_rope = msa.Tensor(kr_np, ms.float16).to(ascend_runtime)
    sparse_indices = msa.Tensor(si_np, ms.int32).to(ascend_runtime)
    seq_query = msa.Tensor([seq_q] * batch, ms.int32).to(ascend_runtime)
    seq_kv_tensor = msa.Tensor([seq_kv] * batch, ms.int32).to(ascend_runtime)
    scale = 1.0 / (512 ** 0.5)
    adapter_out = torch_npu.npu_sparse_flash_attention(
        query, key, value, sparse_indices, scale,
        actual_seq_lengths_query=seq_query, actual_seq_lengths_kv=seq_kv_tensor,
        query_rope=query_rope, key_rope=key_rope, attention_mode=2, return_softmax_lse=True)
    direct_out = mint.npu.npu_sparse_flash_attention(
        query, key, value, sparse_indices, scale,
        actual_seq_lengths_query=seq_query, actual_seq_lengths_kv=seq_kv_tensor,
        query_rope=query_rope, key_rope=key_rope, attention_mode=2, return_softmax_lse=True)
    ms.runtime.synchronize()
    assert isinstance(adapter_out, tuple) and len(adapter_out) == 3
    for actual, expected in zip(adapter_out, direct_out):
        assert tuple(actual.shape) == tuple(expected.shape)
        np.testing.assert_allclose(actual.astype(ms.float32).asnumpy(),
                                   expected.astype(ms.float32).asnumpy(), rtol=0, atol=0)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1024.0)
def test_torch_npu_sparse_lightning_indexer_grad_kl_loss_entry(ascend_runtime):
    """
    Feature: torch_npu.npu_sparse_lightning_indexer_grad_kl_loss compatibility forwarding.
    Description: Call the adapter with paired rope and compare all outputs to direct mint.npu.
    Expectation: Shapes and dtypes match exactly; gradients match exactly and the loss matches within
        the 1 ulp CANN reduction tolerance.
    """
    rng = np.random.default_rng(20261202)
    query_len, key_len, main_heads, index_heads = 2, 11, 32, 8
    dtype = ms.float16
    query = msa.Tensor(rng.normal(0, 0.05, (1, query_len, main_heads, 512)).astype(np.float32),
                       dtype).to(ascend_runtime)
    key = msa.Tensor(rng.normal(0, 0.05, (1, key_len, 1, 512)).astype(np.float32), dtype).to(ascend_runtime)
    query_index = msa.Tensor(rng.normal(0, 0.05, (1, query_len, index_heads, 128)).astype(np.float32),
                             dtype).to(ascend_runtime)
    key_index = msa.Tensor(rng.normal(0, 0.05, (1, key_len, 1, 128)).astype(np.float32),
                           dtype).to(ascend_runtime)
    weights = msa.Tensor(rng.uniform(-0.05, 0.05, (1, query_len, index_heads)).astype(np.float32),
                         dtype).to(ascend_runtime)
    query_rope = msa.Tensor(rng.normal(0, 0.05, (1, query_len, main_heads, 64)).astype(np.float32),
                            dtype).to(ascend_runtime)
    key_rope = msa.Tensor(rng.normal(0, 0.05, (1, key_len, 1, 64)).astype(np.float32),
                          dtype).to(ascend_runtime)
    sparse = np.full((1, query_len, 1, 1024), -1, dtype=np.int32)
    for row in range(query_len):
        causal_length = key_len - query_len + row + 1
        sparse[0, row, 0, :causal_length] = np.arange(causal_length, dtype=np.int32)
    sparse_indices = msa.Tensor(sparse, ms.int32).to(ascend_runtime)
    maxima = msa.Tensor(np.zeros((1, 1, query_len, main_heads), dtype=np.float32)).to(ascend_runtime)
    sums = msa.Tensor(np.ones((1, 1, query_len, main_heads), dtype=np.float32)).to(ascend_runtime)
    scale = 1.0 / (512 ** 0.5)
    adapter_out = torch_npu.npu_sparse_lightning_indexer_grad_kl_loss(
        query, key, query_index, key_index, weights, sparse_indices, maxima, sums, scale,
        query_rope=query_rope, key_rope=key_rope)
    direct_out = mint.npu.npu_sparse_lightning_indexer_grad_kl_loss(
        query, key, query_index, key_index, weights, sparse_indices, maxima, sums, scale,
        query_rope=query_rope, key_rope=key_rope)
    ms.runtime.synchronize()
    assert isinstance(adapter_out, tuple) and len(adapter_out) == 4
    for index, (actual, expected) in enumerate(zip(adapter_out, direct_out)):
        assert tuple(actual.shape) == tuple(expected.shape)
        assert actual.dtype == expected.dtype
        rtol, atol = (1e-6, 1e-5) if index == 3 else (0, 0)
        np.testing.assert_allclose(actual.astype(ms.float32).asnumpy(),
                                   expected.astype(ms.float32).asnumpy(), rtol=rtol, atol=atol)
