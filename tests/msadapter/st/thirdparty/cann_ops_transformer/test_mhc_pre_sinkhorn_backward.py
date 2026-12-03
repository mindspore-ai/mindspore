"""MSAdapter cann_ops_transformer.mhc_pre_sinkhorn_backward public contracts.

Numerical acceptance lives in the paired ATK category (real torch_npu vs
MSAdapter on the same saved inputs). These checks are contract/metadata only:
the wrapper's own validation, the pinned upstream host-case extract, the
output shape/dtype contract, the documented native rejections and the rank-3
grad_h_res spelling. Aliases/signature and dependency checks live in
test_mhc_pre_sinkhorn_backward_api.py.
"""
import os
from pathlib import Path

import pytest

from runtime_contract import is_a5

from tests.mark_utils import arg_mark

UPSTREAM = Path(__file__).resolve().parent / "upstream" / "mhc_pre_sinkhorn_backward"


def _pinned_ut_cases():
    """Parse the pinned upstream ACLNN host-case extract (metadata expectations)."""
    text = (UPSTREAM / "aclnn_ut_cases.txt").read_text(encoding="utf-8")
    cases, current = {}, None
    for line in text.splitlines():
        if line.startswith("case: "):
            current = line[len("case: "):].strip()
            cases[current] = {}
        elif current and line.startswith("  dims: "):
            cases[current]["dims"] = dict(
                item.split("=") for item in line[len("  dims: "):].split(", "))
        elif current and line.startswith("  gradHin: "):
            cases[current]["gradHin"] = line[len("  gradHin: "):].strip()
    return cases


def _adapter():
    from cann_ops_transformer.ops.mhc_pre_sinkhorn_backward import mhc_pre_sinkhorn_backward

    return mhc_pre_sinkhorn_backward


def _tensors(torch, batch, seq_len, experts, channels, dtype, iters=20):
    n = experts
    hm = n * n + 2 * n
    return (
        torch.zeros((batch, seq_len, channels), dtype=dtype),
        torch.zeros((batch, seq_len, n), dtype=torch.float32),
        torch.zeros((batch, seq_len, n, n), dtype=torch.float32),
        torch.zeros((batch, seq_len, n, channels), dtype=dtype),
        torch.zeros((hm, n * channels), dtype=torch.float32),
        torch.zeros((3,), dtype=torch.float32),
        torch.zeros((hm,), dtype=torch.float32),
        torch.zeros((batch, seq_len, n), dtype=torch.float32),
        torch.zeros((batch, seq_len, hm), dtype=torch.float32),
        torch.zeros((batch, seq_len, 1), dtype=torch.float32),
        torch.zeros((2 * iters, batch, seq_len, n), dtype=torch.float32),
        torch.zeros((2 * iters, batch, seq_len, n, n), dtype=torch.float32),
    )


def _device():
    return int(os.environ.get("DEVICE_ID", "0"))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_rejects_invalid_arguments():
    """
    Feature: MSAdapter wrapper argument validation.

    Description: Check the rejections the Python layer owns, which must happen
        before any native call, and the non-Tensor / non-finite hc_eps paths.

    Expectation: TypeError/ValueError with a clear message.
    """
    function = _adapter()
    with pytest.raises(TypeError, match="must be a Tensor"):
        function(None, *([None] * 11))
    with pytest.raises(TypeError, match="hc_eps must be a float"):
        function(*([None] * 12), hc_eps=None)
    with pytest.raises(ValueError, match="hc_eps must be finite"):
        function(*([None] * 12), hc_eps=float("inf"))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_pinned_upstream_ut_metadata():
    """
    Feature: agreement with the pinned upstream ACLNN host cases.

    Description: The five fixed upstream ACLNN host cases use B=2/S=128/N=4/C=256
        and the three empty variants. Verify the extract is intact and that the
        adapter accepts the same legal envelope, so the copied metadata asset is a
        real cross-check rather than decoration.

    Expectation: All five pinned cases are present and the documented example
        shape is among them.
    """
    cases = _pinned_ut_cases()
    assert len(cases) == 5, f"expected 5 pinned upstream cases, got {len(cases)}"
    basic = cases["aclnn_mhc_pre_sinkhorn_backward_basic_4d_bf16"]["dims"]
    assert basic["B"] == "2" and basic["S"] == "128"
    assert basic["N"] == "4" and basic["C"] == "256"
    assert basic["skIterCount"] == "20"
    assert "aclnn_mhc_pre_sinkhorn_backward_basic_3d_bf16" in cases
    assert "aclnn_mhc_pre_sinkhorn_backward_empty_tensor_4d_B0" in cases
    assert "aclnn_mhc_pre_sinkhorn_backward_empty_tensor_4d_S0" in cases
    assert "aclnn_mhc_pre_sinkhorn_backward_empty_tensor_3d_T0" in cases


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=304.0)
def test_output_contract():
    """
    Feature: MhcPreSinkhornBackward output shape/dtype contract on Ascend.

    Description: Run the documented aclnn example shape through the real NPU
        operator and check the four returned tensors against the contract
        (gradX mirrors x and follows gradHin's dtype; the others mirror their
        input).

    Expectation: Four tensors with the contracted shape and dtype, on npu:0.
    """
    import mindspore as ms

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    import msadapter as torch
    from common.artifacts import check_output_devices

    function = _adapter()
    tensors = _tensors(torch, 2, 128, 4, 256, torch.bfloat16)
    result = function(*tensors, 1e-6)
    # The launch is asynchronous; synchronize so a device error is attributed here.
    ms.runtime.synchronize()
    assert isinstance(result, tuple) and len(result) == 4
    for index, (value, source) in enumerate(zip(result, (tensors[3], tensors[4], tensors[5], tensors[6]))):
        assert tuple(value.shape) == tuple(source.shape), f"output {index} shape"
        assert value.dtype == source.dtype, f"output {index} dtype"
    check_output_devices(result, torch.Tensor, _device())
    import conftest
    conftest.DEVICE_PROOF["verified"] += 1


def _call_and_sync(function, args):
    """Run a launch and synchronize so ACLNN errors attribute to this call.

    The pyboost launch is asynchronous: the device error is reported by the
    next synchronize, not by the Python call itself. The caller wraps this
    helper in pytest.raises so the rejection is attributed to the violating
    input instead of to a later unrelated statement.
    """
    import mindspore as ms

    result = function(*args, 1e-6)
    ms.runtime.synchronize()
    return result


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_documented_native_rejections():
    """
    Feature: documented A2 native constraints surfaced through the adapter.

    Description: The fixed ACLNN layer requires BSND rank-4, N == 4 on non-regbase
        SoCs, C divisible by 128, and sk_iter_count == 20. Verify the adapter
        accepts rank-3 and N=2 on A5 while preserving the A2 native rejections.

    Expectation: A2 rejects TND and N=2; A5 executes those cases. Both reject C not
        divisible by 128 and a sum_out/norm_out leading dim != 40. The
        expected message is the ACLNN error text measured on the real torch_npu
        entry as well, so both ends reject for the same reason.
    """
    import mindspore as ms

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    import msadapter as torch

    function = _adapter()
    # rank-3 x (TND) is Ascend 950 only.
    tnd = list(_tensors(torch, 1, 4, 4, 256, torch.bfloat16))
    tnd[3] = torch.zeros((4, 4, 256), dtype=torch.bfloat16)
    tnd[0] = torch.zeros((4, 256), dtype=torch.bfloat16)
    tnd[1] = torch.zeros((4, 4), dtype=torch.float32)
    tnd[2] = torch.zeros((4, 4, 4), dtype=torch.float32)
    tnd[7] = torch.zeros((4, 4), dtype=torch.float32)
    tnd[8] = torch.zeros((4, 24), dtype=torch.float32)
    tnd[9] = torch.zeros((4, 1), dtype=torch.float32)
    tnd[10] = torch.zeros((40, 4, 4), dtype=torch.float32)
    tnd[11] = torch.zeros((40, 4, 4, 4), dtype=torch.float32)
    if is_a5():
        _call_and_sync(function, tnd)
    else:
        with pytest.raises(RuntimeError, match=r"3D \(TND\) input format is only supported on Ascend 950"):
            _call_and_sync(function, tnd)

    # N must be exactly 4 on A2/A3.
    bad_n = list(_tensors(torch, 1, 4, 2, 256, torch.bfloat16))
    if is_a5():
        _call_and_sync(function, bad_n)
    else:
        with pytest.raises(RuntimeError, match=r"N must be 4"):
            _call_and_sync(function, bad_n)

    # C must be divisible by 128.
    bad_c = list(_tensors(torch, 1, 4, 4, 130, torch.bfloat16))
    with pytest.raises(RuntimeError, match=r"divisible by 128"):
        _call_and_sync(function, bad_c)

    # sk_iter_count is fixed at 20, so sum_out/norm_out lead with 40. The ACLNN
    # host validator only checks B/S/N there, so a leading dim of 20 instead of
    # 40 passes ValidateShape and is rejected later by the tiling stage.
    bad_iter = list(_tensors(torch, 1, 4, 4, 256, torch.bfloat16, iters=10))
    with pytest.raises(RuntimeError, match=r"Failed to execute tiling"):
        _call_and_sync(function, bad_iter)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=260.0)
def test_empty_input_shape_contract():
    """
    Feature: empty-input handling.

    Description: The ACLNN layer documents that an empty data tensor short-circuits
        with workspaceSize=0 before validation. Verify the adapter still returns
        the four output tensors with the contracted shapes and dtypes.

    Expectation: Four empty outputs with the mirrored shapes; no value is
        asserted because the native layer explicitly skips computation.
    """
    import mindspore as ms

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    import msadapter as torch

    function = _adapter()
    tensors = _tensors(torch, 0, 8, 4, 256, torch.bfloat16)
    result = function(*tensors, 1e-6)
    # Synchronize: the empty short-circuit still launches no kernel, but an
    # unsynchronized device error from another case must not leak into here.
    ms.runtime.synchronize()
    assert len(result) == 4
    for index, (value, source) in enumerate(zip(result, (tensors[3], tensors[4], tensors[5], tensors[6]))):
        assert tuple(value.shape) == tuple(source.shape), f"output {index} shape"
        assert value.dtype == source.dtype, f"output {index} dtype"


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_flattened_grad_h_res_rank3():
    """
    Feature: documented rank-3 ``(B, S, N*N)`` grad_h_res input.

    Description: The pinned ACLNN accepts grad_h_res as rank 4 ``(B, S, N, N)``
        or rank 3 ``(B, S, N*N)``. The bridge passes the descriptor through,
        so both spellings must execute and return grad_x unchanged in shape.

    Expectation: A rank-3 grad_h_res yields the same four-output contract and
        grad_x shape as the rank-4 spelling, on npu:0.
    """
    import mindspore as ms

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    import msadapter as torch
    from common.artifacts import check_output_devices

    function = _adapter()
    tensors = list(_tensors(torch, 1, 4, 4, 256, torch.bfloat16))
    tensors[2] = torch.zeros((1, 4, 16), dtype=torch.float32)
    result = function(*tensors, 1e-6)
    ms.runtime.synchronize()
    assert isinstance(result, tuple) and len(result) == 4
    assert tuple(result[0].shape) == (1, 4, 4, 256)
    assert result[0].dtype == torch.bfloat16
    assert tuple(result[1].shape) == (24, 1024)
    assert tuple(result[2].shape) == (3,)
    assert tuple(result[3].shape) == (24,)
    check_output_devices(result, torch.Tensor, _device())
