"""GBSA paired acceptance against real torch_npu on identical inputs."""
from pathlib import Path

from common.runner import run_paired


def test_generic_block_sparse_attention_atk(request, record_property):
    """
    Feature: GenericBlockSparseAttention paired third-party acceptance on A5.
    Description: Run the build-verified paged causal forward cases through real torch_npu and
        MSAdapter on the same saved inputs. The selfbuilt group replays byte-identical upstream
        planner metadata on both ends (including a skip-block case that selects only blocks
        {0,2} / {1,3} with inflated values on the skipped blocks); the selfbuilt_msplan group
        plans independently on the MS side while the torch side keeps the shared upstream plan.
        Attention outputs are compared at the operator's documented 2e-2 gate; empty softmax_lse
        placeholders are annotated rather than counted as numeric agreements.
    Expectation: All 6 selfbuilt and 2 selfbuilt_msplan cases pass on both ends, which share
        the same CANN path, device and native provider libraries; bitwise agreement and max abs
        error are recorded per output.
    """
    run_paired(request, record_property, Path(__file__).with_name("gbsa_paired.py"),
               "generic_block_sparse_attention", {"selfbuilt": 6, "selfbuilt_msplan": 2})
