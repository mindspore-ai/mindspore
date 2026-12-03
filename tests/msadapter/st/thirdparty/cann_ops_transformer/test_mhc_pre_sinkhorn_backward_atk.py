"""Paired ATK acceptance for cann_ops_transformer.mhc_pre_sinkhorn_backward."""
from pathlib import Path

from common.runner import run_paired


def test_mhc_pre_sinkhorn_backward_accuracy(request, record_property):
    """
    Feature: MhcPreSinkhornBackward paired third-party accuracy on A2.

    Description: Generate the real forward-consistent inputs once with the pinned
        upstream generator, then run the real torch_npu entry and the MSAdapter
        entry in separate processes on the same saved inputs and compare all four
        gradients.

    Expectation: Every case in each group meets the fixed paired standard; the
        group denominators match the case matrix exactly.
    """
    run_paired(
        request,
        record_property,
        Path(__file__).with_name("mhc_psb_paired.py"),
        "mhc_pre_sinkhorn_backward",
        {"c256": 2, "c4096": 5, "c7168": 5},
    )
