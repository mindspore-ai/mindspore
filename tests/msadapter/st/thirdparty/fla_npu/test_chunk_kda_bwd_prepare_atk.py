"""All vendored bwd-prepare ATK cases against the real upstream torch_npu path."""
from pathlib import Path

from common.runner import run_paired


def test_chunk_kda_bwd_prepare_atk(request, record_property):
    """
    Feature: bwd-prepare paired ATK acceptance on A2/A5.
    Description: Run the pinned upstream cases plus the MS-owned layout/tail/varlen cases
        through real upstream torch_npu and MSAdapter on the same saved inputs.
    Expectation: All outputs satisfy the original mixed_tolerance_bm comparison parameters.
    """
    # Unsupported A5 provider options are explicit exception contracts; the
    # shared report keeps them separate from actual tensor accuracy.
    run_paired(request, record_property, Path(__file__).with_name("chunk_kda_bwd_prepare_paired.py"),
               "chunk_kda_bwd_prepare", {"atk": 1, "extra": 34})
