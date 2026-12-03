"""Paired acceptance: real torch_npu cann_ops_transformer against MSAdapter."""
from pathlib import Path

from common.runner import run_paired

import block_attention_residuals_reference as reference


def test_block_attention_residuals_atk(request, record_property):
    """
    Feature: block_attention_residuals paired acceptance on A2.
    Description: Replay every declared case through real torch_npu and MSAdapter on the same saved inputs.
    Expectation: Every output satisfies the fixed dtype tolerance against the real upstream result.
    """
    expected = {"atk": reference.case_count()}
    if sum(expected.values()) <= 0:
        raise AssertionError("The paired case matrix is empty")
    run_paired(request, record_property, Path(__file__).with_name("block_attention_residuals_paired.py"),
               "block_attention_residuals", expected)
