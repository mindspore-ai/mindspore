"""SparseFlashMla paired acceptance against real torch_npu on identical inputs."""
from pathlib import Path

from common.runner import run_paired


def test_sparse_flash_mla_atk(request, record_property):
    """
    Feature: SparseFlashMla paired third-party acceptance on A5.
    Description: Run the build-verified forward scenarios (BSND sparse TopK with and without the
        LSE output, and the official CSA planner-example paged recipe whose compressed indices
        follow the upstream per-token causal sampling) through real torch_npu and MSAdapter on the
        same saved inputs, including byte-identical upstream planner metadata. The cases are
        generated in-repo (no upstream ATK case set exists for this operator), so the group is
        named ``selfbuilt``.
    Expectation: All 3 cases pass on both ends, which share the same CANN path, device and
        native provider libraries; bitwise agreement and max abs error are recorded per output.
    """
    run_paired(request, record_property, Path(__file__).with_name("sfmla_paired.py"),
               "sparse_flash_mla", {"selfbuilt": 3})
