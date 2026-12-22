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
"""MhcPreSinkhorn forward and first-order gradient checks."""

import os
from importlib import import_module

import numpy as np
import pytest

from tests.mark_utils import arg_mark


# Three representative A2 rows (fp16/bf16 at C=4096/7168, plus a S-tail row),
# all taken from the frozen ACLNN ST matrix. The pinned NumPy golden supplies
# the diagnostic values; the ATK entry carries the real torch_npu main standard.
CASES = (
    "mhc_pre_sinkhorn_st_01_float16_4d_d4096_s1_nograd",
    "mhc_pre_sinkhorn_st_02_bfloat16_4d_d7168_s2_grad",
    "mhc_pre_sinkhorn_st_41_bfloat16_4d_d4096_s3_nograd",
)


def _device_proof():
    """The library conftest counts how many real npu:0 outputs were verified."""
    import conftest
    return conftest.DEVICE_PROOF


@pytest.fixture(name="dut")
def _dut():
    # Register the MSAdapter compatibility packages before importing the CANN entry point.
    import_module("mindspore.msadapter")
    from cann_ops_transformer import mhc_pre_sinkhorn
    from cann_ops_transformer.ops import mhc_pre_sinkhorn as ops_alias

    assert mhc_pre_sinkhorn is ops_alias
    return mhc_pre_sinkhorn


def _load(case_id):
    import mhc_pre_sinkhorn_reference as original

    _, all_cases = original.load_cases()
    for case in all_cases:
        if case["id"] == case_id:
            return case
    raise ValueError("Selected case missing from the pinned matrix")


def _tensor(torch, values, dtype):
    device = int(os.environ.get("DEVICE_ID", "0"))
    return torch.from_numpy(np.ascontiguousarray(values)).to(f"npu:{device}").to(dtype=dtype)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=296.0)
@pytest.mark.parametrize("case_id", CASES)
def test_mhc_pre_sinkhorn_forward(dut, case_id, record_property):
    """
    Feature: MhcPreSinkhorn A2 forward values on real device.
    Description: Replay a frozen ACLNN ST row and compare the returned tensors to the
        pinned NumPy golden on npu:0.
    Expectation: Outputs are on the requested device and match the original per-output tolerance.
    """
    import mindspore as ms
    import msadapter as torch

    import mhc_pre_sinkhorn_reference as original
    from common.artifacts import check_output_devices

    case = _load(case_id)
    inputs = original.build_inputs(case)
    reference = original.compute_reference(case, inputs)
    x_dtype = torch.float16 if case["x_dtype"] == "float16" else torch.bfloat16
    x = _tensor(torch, inputs["x"], x_dtype)
    phi = _tensor(torch, inputs["phi"], torch.float32)
    alpha = _tensor(torch, inputs["alpha"], torch.float32)
    bias = _tensor(torch, inputs["bias"], torch.float32)
    attrs = case["attrs"]
    hin, h_post, h_res = dut(x, phi, alpha, bias, attrs["hc_mult"], attrs["num_iters"],
                             attrs["hc_eps"], attrs["norm_eps"])
    device = int(os.environ.get("DEVICE_ID", "0"))
    check_output_devices((hin, h_post, h_res), torch.Tensor, device)
    _device_proof()["verified"] += 1
    values = (hin.astype(ms.float32).asnumpy(), h_post.astype(ms.float32).asnumpy(),
              h_res.astype(ms.float32).asnumpy())
    for index, tolerance in enumerate(case["tolerances"]):
        np.testing.assert_allclose(values[index], reference[index].astype(np.float32),
                                   rtol=tolerance[0], atol=tolerance[1])
    record_property("case", case["id"])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_mhc_pre_sinkhorn_contract(dut):
    """
    Feature: cann_ops_transformer.mhc_pre_sinkhorn public contract.
    Description: Check the alias, signature and defaults, the three-output structure,
        dtype/shape rules and documented rejection of invalid argument types.
    Expectation: Aliases match and invalid types raise the documented exceptions.
    """
    import inspect
    import mindspore as ms
    import msadapter as torch

    from cann_ops_transformer import mhc_pre_sinkhorn as top_level
    from cann_ops_transformer.ops import mhc_pre_sinkhorn as ops_level
    from cann_ops_transformer.ops.mhc import mhc_pre_sinkhorn as nested

    assert dut is top_level is ops_level is nested
    assert str(inspect.signature(dut)) == (
        "(x, phi, alpha, bias, hc_mult, num_iters, hc_eps=1e-06, norm_eps=1e-06)")
    n, c = 4, 4096
    x = torch.zeros((1, 2, n, c), dtype=torch.bfloat16)
    phi = torch.zeros((n * n + 2 * n, n * c), dtype=torch.float32)
    alpha = torch.ones((3,), dtype=torch.float32)
    bias = torch.zeros((n * n + 2 * n,), dtype=torch.float32)
    outputs = dut(x, phi, alpha, bias, n, 20)
    assert isinstance(outputs, tuple) and len(outputs) == 3
    hin, h_post, h_res = outputs
    assert tuple(hin.shape) == (1, 2, c) and hin.dtype == ms.bfloat16
    assert tuple(h_post.shape) == (1, 2, n) and h_post.dtype == ms.float32
    assert tuple(h_res.shape) == (1, 2, n * n) and h_res.dtype == ms.float32
    with pytest.raises(TypeError):
        dut(x, phi, alpha, bias, 4.0, 20)
    with pytest.raises(TypeError):
        dut(x, phi, alpha, bias, n, "20")


def _training_inputs(torch, partial):
    """Generate bounded nonzero projections for a four-stream BSND training step."""
    rng = np.random.default_rng(992)

    def make(shape, scale, dtype=torch.float32):
        data = rng.normal(0, scale, shape).astype(np.float32)
        return _tensor(torch, data, dtype)

    inputs = (make((1, 16, 4, 4096), 0.2, torch.bfloat16), make((24, 16384), 0.002),
              make((3,), 0.3), make((24,), 0.1))
    for index, tensor in enumerate(inputs):
        tensor.requires_grad_(not partial or index == 1)
    gradients = (make((1, 16, 4096), 0.1, torch.bfloat16), make((1, 16, 4), 0.2), make((1, 16, 16), 0.2))
    return inputs, gradients


def _explicit_gradients(inputs, attrs, gradients):
    """Use the native training state directly as the reference for autograd."""
    from mindspore.msa_thirdparty._extension import load_extension
    from cann_ops_transformer import mhc_pre_sinkhorn_backward

    raw = load_extension().cann_ops_transformer.mhc_pre_sinkhorn(*inputs, *attrs, True)
    state = raw[3:]
    assert [tuple(t.shape) for t in state] == [
        (1, 16, 4), (1, 16, 24), (1, 16, 1), (40, 1, 16, 4), (40, 1, 16, 4, 4)]
    return mhc_pre_sinkhorn_backward(*gradients, *inputs, *state, attrs[2])


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=0.3)
@pytest.mark.parametrize("partial", [False, True])
def test_mhc_pre_sinkhorn_autograd(dut, partial):
    """
    Feature: Sinkhorn Pre participates in first-order autograd.
    Description: Compare all three outputs or only the hidden output with explicit backward.
    Expectation: Match the requested gradients and leave frozen inputs untouched.
    """
    import msadapter as torch

    inputs, gradients = _training_inputs(torch, partial)
    attrs = (4, 20, 1e-5, 1e-6)
    with torch.no_grad():
        reference = dut(*inputs, *attrs)
        assert all(not value.requires_grad for value in reference)
        if partial:
            gradients = (gradients[0], torch.zeros_like(gradients[1]), torch.zeros_like(gradients[2]))
        expected = _explicit_gradients(inputs, attrs, gradients)

    outputs = dut(*inputs, *attrs)
    assert len(outputs) == 3 and all(value.requires_grad for value in outputs)
    for actual, target in zip(outputs, reference):
        np.testing.assert_array_equal(actual.float().asnumpy(), target.float().asnumpy())
    if partial:
        outputs[0].backward(gradients[0])
    else:
        torch.autograd.backward(outputs, gradients)
    assert len(expected) == len(inputs)
    for tensor, target in zip(inputs, expected):
        if not tensor.requires_grad:
            assert tensor.grad is None
            continue
        assert tensor.grad is not None and tensor.grad.dtype == tensor.dtype
        actual = tensor.grad.float().asnumpy()
        assert np.isfinite(actual).all() and np.any(actual)
        np.testing.assert_allclose(actual, target.float().asnumpy(), rtol=1e-5, atol=1e-6)
