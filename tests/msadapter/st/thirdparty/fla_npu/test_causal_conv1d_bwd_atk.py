"""All vendored CausalConv1d BWD ATK cases against the real upstream torch_npu path."""
from pathlib import Path

from common.runner import run_paired


def test_causal_conv1d_bwd_atk(request, record_property):
    """
    Feature: CausalConv1d BWD paired ATK acceptance on A2/A5.
    Description: Run all 200 pinned upstream cases through real torch_npu and MSAdapter on the same inputs.
    Expectation: Both outputs satisfy the original mixed_tolerance_bm comparison parameters.
    """
    run_paired(request, record_property, Path(__file__).with_name("causal_conv1d_bwd_paired.py"),
               "causal_conv1d_bwd", {"atk": 200})
