"""All vendored recompute ATK cases against the real upstream torch_npu path."""
from pathlib import Path

from common.runner import run_paired


def test_chunk_kda_bwd_recompute_atk(request, record_property):
    """
    Feature: recompute paired ATK acceptance on A5.
    Description: Run the three pinned upstream cases plus the MS-owned boundary/dtype/attribute cases
        through real upstream torch_npu and MSAdapter on the same saved inputs.
    Expectation: All returned tensors match the real upstream NPU results exactly, including
        the optional gate output when present. No case is skipped.
    """
    run_paired(request, record_property, Path(__file__).with_name("chunk_kda_bwd_recompute_paired.py"),
               "chunk_kda_bwd_recompute", {"atk": 3, "extra": 24})
