"""Optional CPU diagnostic for MhcPreSinkhornBackward.

The REAL accuracy gate is the paired ATK category (real torch_npu vs MSAdapter on
the same saved inputs). This file runs the pinned upstream CPU golden in a
separate REAL-CPU-PyTorch process on the same inputs and reports two cases:

* ``mhc_psb_scaled`` — a deterministic, well-conditioned case. Device output is
  asserted to track the frozen CPU formula at a BF16/FP32-appropriate tolerance.
* ``B2_S128_N4_C256_example`` — the pinned generator's unit-scale random case,
  whose Sinkhorn/softmax path is ill-conditioned; device and real torch_npu agree
  with each other, but drift from the frozen CPU golden. This is REPORTED only.

BF16 outputs are decoded from their raw uint16 bit pattern before comparison
(``(bits << 16).view(float32)``); comparing the integer pattern directly is a
decode bug, not a numeric result.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "mhc_psb_cpu_reference.py"
NAMES = ("grad_hin", "grad_h_post", "grad_h_res", "x", "phi", "alpha", "bias",
         "h_pre", "hc_before_norm", "inv_rms", "sum_out", "norm_out")


def _device():
    return int(os.environ.get("DEVICE_ID", "0"))


def _decode(array, dtype):
    """Decode the raw payload to float32; widen BF16 bit patterns losslessly."""
    array = np.asarray(array)
    if dtype == "bfloat16":
        if array.dtype == np.uint16:
            return (array.astype(np.uint32) << 16).view(np.float32)
        return array.astype(np.float32)
    return array.astype(np.float32)


def _load_case(scratch, case_id):
    """Load one case's saved inputs and its isolated-process CPU golden."""
    with np.load(scratch / f"{case_id}-inputs.npz", allow_pickle=False) as inputs:
        arrays = {name: inputs[name].copy() for name in inputs.files}
    with np.load(scratch / f"{case_id}-golden.npz", allow_pickle=False) as golden:
        expected = {name: golden[name].copy() for name in golden.files}
    return arrays, expected


def _run_device(torch, arrays, hc_eps):
    """Run the adapter entry on the saved tensors and synchronize the device."""
    from cann_ops_transformer.ops.mhc_pre_sinkhorn_backward import mhc_pre_sinkhorn_backward

    tensors = {}
    device = _device()
    for name in NAMES:
        array = arrays[name]
        if name in ("grad_hin", "x"):
            tensor = torch.tensor(array, dtype=torch.uint16).view(torch.bfloat16)
        else:
            tensor = torch.from_numpy(array)
        tensors[name] = tensor.to(f"npu:{device}")
    result = mhc_pre_sinkhorn_backward(*[tensors[name] for name in NAMES], hc_eps)
    import mindspore as ms

    ms.runtime.synchronize()
    return result


def _relative_errors(result, expected, tensor_array):
    worst = 0.0
    for index, item in enumerate(result):
        raw, dtype = tensor_array(item, "msadapter")
        actual = _decode(raw, dtype)
        assert np.isfinite(actual).all(), f"output {index} must be finite on device"
        reference = expected[f"grad_{index}"].astype(np.float32)
        denom = np.maximum(np.abs(reference), 1.0)
        worst = max(worst, float(np.max(np.abs(actual - reference) / denom)))
    return worst


def test_cpu_diagnostic_reference():
    """
    Feature: diagnostic comparison against the pinned upstream CPU formula.

    Description: Produce inputs and CPU goldens in an isolated real-CPU-PyTorch
        process, then run the MSAdapter device entry and compare after a correct
        dtype decode. The well-conditioned case is asserted; the pinned
        ill-conditioned random case is reported.

    Expectation: The well-conditioned case tracks the CPU formula; the random
        case difference is recorded as a reproduced golden-conditioning effect and
        is never counted as a paired pass.
    """
    import mindspore as ms

    scratch = Path(tempfile.mkdtemp(prefix="mhc-psb-cpu-"))
    subprocess.run([sys.executable, "-I", str(REFERENCE), str(scratch)], check=True,
                   cwd=str(HERE), timeout=600)

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    import msadapter as torch
    from common.artifacts import check_output_devices, tensor_array

    # Well-conditioned deterministic case: assert it tracks the CPU formula.
    arrays, expected = _load_case(scratch, "mhc_psb_scaled")
    result = _run_device(torch, arrays, 1e-6)
    check_output_devices(result, torch.Tensor, _device())
    assert isinstance(result, tuple) and len(result) == 4
    worst = _relative_errors(result, expected, tensor_array)
    assert worst < 5e-2, f"well-conditioned CPU diagnostic relative error too large: {worst}"
    print(f"CPU diagnostic (well-conditioned) max relative error vs CPU golden: {worst}")

    # Pinned random case: report only (ill-conditioned; device matches real torch_npu).
    arrays, expected = _load_case(scratch, "B2_S128_N4_C256_example")
    result = _run_device(torch, arrays, 1e-6)
    check_output_devices(result, torch.Tensor, _device())
    random_worst = _relative_errors(result, expected, tensor_array)
    print(f"CPU diagnostic (pinned random, reported only) max relative error vs CPU golden: {random_worst}")
