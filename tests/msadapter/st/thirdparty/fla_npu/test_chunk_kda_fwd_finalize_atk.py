"""All vendored Finalize ATK cases against the real upstream torch_npu path."""
from pathlib import Path

from common.runner import run_paired


def test_chunk_kda_fwd_finalize_atk(request, record_property):
    """
    Feature: Finalize paired ATK acceptance on A2/A5.
    Description: Run all 200 pinned cases through real upstream torch_npu and MSAdapter on the same inputs.
    Expectation: All outputs satisfy the original mixed_tolerance_bm comparison parameters.
    """
    run_paired(request, record_property, Path(__file__).with_name("finalize_paired.py"),
               "chunk_kda_fwd_finalize", {"atk": 200})
