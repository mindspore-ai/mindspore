"""Paired acceptance: real torch_npu against MSAdapter on the pinned matrix.

The upstream repository ships no ATK JSON for this metadata operator; its fixed
coverage is the ordinary pytest META_* matrix. That matrix is the fixed case
source, and the primary standard is the real upstream torch_npu output on the
same saved descriptors. Metadata is int32 scheduling data, so the comparison is
integer exact (rtol=0, atol=0), scoped to the prefix the native kernel actually
defines (the LiV2Metadata struct, 1280 of the 2048 output slots); the tail bytes
are never written by the kernel and vary call to call even on real torch_npu.
No CPU golden is computed or consulted.
"""

from pathlib import Path

from common.runner import run_paired


def test_lightning_indexer_metadata_atk(request, record_property):
    """
    Feature: Paired metadata acceptance on A2/A5.
    Description: Run all 22 pinned upstream combinations through real torch_npu and MSAdapter on the same inputs.
    Expectation: The kernel-defined 1280-element int32 prefix is bit-identical between the two
        ends (the 1280..2047 tail is never written by the native kernel and is not compared).
    """
    run_paired(request, record_property, Path(__file__).with_name("metadata_paired.py"),
               "lightning_indexer_metadata", {"upstream_metadata": 22})
