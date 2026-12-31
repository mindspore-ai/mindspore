"""GBSA paired acceptance against real torch_npu on identical inputs."""
from pathlib import Path

from common.runner import run_paired


def test_generic_block_sparse_attention_atk(request, record_property):
    """
    Feature: GenericBlockSparseAttention paired third-party acceptance on A5.
    Description: Run the build-verified paged causal forward cases through real torch_npu and
        MSAdapter on the same saved inputs (including byte-identical upstream planner metadata),
        then compare attention outputs at the operator's documented 2e-2 gate.
    Expectation: All 5 cases pass on both ends, which share the same CANN path, device and
        native provider libraries; bitwise agreement and max abs error are recorded per output.
    """
    run_paired(request, record_property, Path(__file__).with_name("gbsa_paired.py"),
               "generic_block_sparse_attention", {"atk": 5})
