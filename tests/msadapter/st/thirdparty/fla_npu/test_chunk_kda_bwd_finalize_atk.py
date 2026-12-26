"""All pinned bwd-finalize ATK cases plus MS-owned extras against real torch_npu."""
from pathlib import Path

from common.runner import run_paired


def test_chunk_kda_bwd_finalize_atk(request, record_property):
    """
    Feature: bwd-finalize paired ATK acceptance on A2/A5.
    Description: Run the pinned upstream case and 40 MS-owned extras through real torch_npu
        and MSAdapter on identical saved inputs.
    Expectation: Every output satisfies the original mixed_tolerance_bm comparison parameters.
    """
    # Unsupported A5 provider options are explicit exception contracts; the
    # shared report keeps them separate from actual tensor accuracy.
    run_paired(request, record_property, Path(__file__).with_name("chunk_kda_bwd_finalize_paired.py"),
               "chunk_kda_bwd_finalize", {"atk": 1, "extra": 40})
