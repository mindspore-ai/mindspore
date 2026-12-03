"""Paired real torch_npu vs MSAdapter acceptance for MhcPost."""
from pathlib import Path

from common.runner import run_paired


def test_mhc_post_paired(request, record_property):
    """
    Feature: MhcPost paired third-party acceptance on A2/A5.
    Description: Run the fixed forward case space through the real torch_npu upstream entry and MSAdapter,
                 using the same saved inputs, and compare the single output.
    Expectation: All 8 device cases and 2 owned non-contiguous variants meet the registered
                 mixed_tolerance_bm standard against the real torch_npu baseline; the CPU reference stays
                 diagnostic. Twelve chip-contract cases compare values on A5 and check native errors on A2.
    """
    run_paired(request, record_property, Path(__file__).with_name("mhc_post_paired.py"),
               "mhc_post", {"atk": 8, "extra": 2, "chip_contract": 12})
