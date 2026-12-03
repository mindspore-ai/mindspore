"""All pinned MhcPreSinkhorn cases against the real upstream torch_npu path."""
from pathlib import Path

from common.runner import run_paired


def test_mhc_pre_sinkhorn_atk(request, record_property):
    """
    Feature: MhcPreSinkhorn paired ATK acceptance on A2.
    Description: Run every fixed ACLNN ST row through real cann_ops_transformer torch_npu and
        MSAdapter on the same saved inputs, comparing hin against the x-dtype tolerance and
        hPost/hRes against the frozen 1e-4 float32 tolerance.
    Expectation: All 100 paired outputs (50 rows x hin + float32 pair) meet the original standard.
    """
    run_paired(request, record_property, Path(__file__).with_name("mhc_pre_sinkhorn_paired.py"),
               "mhc_pre_sinkhorn", {"atk_hin": 50, "atk_f32": 50})
