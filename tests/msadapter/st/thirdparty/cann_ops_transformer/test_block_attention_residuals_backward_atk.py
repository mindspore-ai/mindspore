"""Paired real torch_npu vs MSAdapter acceptance for BlockAttentionResidualsGrad."""
from pathlib import Path

from common.runner import run_paired


def test_block_attention_residuals_backward_paired(request, record_property):
    """
    Feature: BlockAttentionResidualsGrad paired third-party accuracy on A2.
    Description: Run the fixed case space through the real torch_npu upstream entry and MSAdapter, using the
                 same saved inputs, and compare the four gradients.
    Expectation: All 14 device cases and 4 owned variants meet the paired standard; CPU reference stays diagnostic.
                 Synchronous launch attributes provider tiling errors to the launching case.
    """
    run_paired(request, record_property, Path(__file__).with_name("block_attention_residuals_backward_paired.py"),
               "block_attention_residuals_backward", {"atk": 14, "extra": 4}, launch_blocking=True)
