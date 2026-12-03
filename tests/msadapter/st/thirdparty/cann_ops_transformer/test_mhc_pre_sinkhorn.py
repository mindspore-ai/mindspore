"""MS-owned MhcPreSinkhorn forward cases derived from the frozen ACLNN matrix."""

import os

import numpy as np
import pytest

import conftest
import mhc_pre_sinkhorn_reference as original
from common.artifacts import check_output_devices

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
    return conftest.DEVICE_PROOF


@pytest.fixture(name="dut")
def _dut():
    from cann_ops_transformer import mhc_pre_sinkhorn
    from cann_ops_transformer.ops import mhc_pre_sinkhorn as ops_alias

    assert mhc_pre_sinkhorn is ops_alias
    return mhc_pre_sinkhorn


def _load(case_id):
    _, all_cases = original.load_cases()
    for case in all_cases:
        if case["id"] == case_id:
            return case
    raise ValueError("Selected case missing from the pinned matrix")


def _tensor(torch, values, dtype):
    return torch.from_numpy(np.ascontiguousarray(values)).to(dtype)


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


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_mhc_pre_sinkhorn_no_autograd_gap(dut):
    """
    Feature: mhc_pre_sinkhorn forward-only autograd gap (D1).
    Description: Upstream switches to an autograd.Function when any input requires_grad;
        this adapter always runs the forward-only ACLNN path, so requires_grad inputs are
        accepted but the outputs stay non-differentiable. Pin that so the divergence cannot
        silently change into either a crash at call time or a fake gradient.
    Expectation: The call succeeds, all three outputs declare requires_grad=False with no
        grad_fn, and calling backward on them raises instead of producing gradients.
    """
    import mindspore as ms
    import msadapter as torch

    n, c = 4, 4096
    x = torch.zeros((1, 2, n, c), dtype=torch.float16).requires_grad_(True)
    phi = torch.zeros((n * n + 2 * n, n * c), dtype=torch.float32).requires_grad_(True)
    alpha = torch.ones((3,), dtype=torch.float32).requires_grad_(True)
    bias = torch.zeros((n * n + 2 * n,), dtype=torch.float32).requires_grad_(True)
    outputs = dut(x, phi, alpha, bias, n, 20)
    for tensor in outputs:
        assert tensor.requires_grad is False
        assert tensor.grad_fn is None
    with pytest.raises(RuntimeError):
        outputs[0].astype(ms.float32).sum().backward()
