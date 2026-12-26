"""Paired real torch_npu vs MSAdapter acceptance for MhcPostBackward."""
from pathlib import Path

from common.runner import run_paired


def test_mhc_post_backward_paired(request, record_property):
    """
    Feature: MhcPostBackward paired third-party accuracy on A2.
    Description: Run the fixed case space through the real torch_npu upstream entry and MSAdapter, using the
                 same saved inputs, and compare the four gradients.
    Expectation: All 8 device cases and 2 owned variants meet the pinned mixed_tolerance_bm standard;
                 the CPU reference stays diagnostic.
    """
    run_paired(request, record_property, Path(__file__).with_name("mhc_post_backward_paired.py"),
               "mhc_post_backward", {"atk": 8, "extra": 2})
