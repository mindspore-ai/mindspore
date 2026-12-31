"""SparseLightningIndexerKlLossGrad paired acceptance against real torch_npu on identical inputs."""
from pathlib import Path

from common.runner import run_paired


def test_sparse_lightning_indexer_kl_loss_grad_atk(request, record_property):
    """
    Feature: SparseLightningIndexerKlLossGrad paired third-party acceptance on A5.
    Description: Run the documented backward recipe (TND, N2=1, mask_mode=3, cmp_ratio=4, planner
        metadata, all five optional descriptors real) through real torch_npu and MSAdapter on the
        same saved fp16 inputs, including byte-identical upstream planner metadata.
    Expectation: Both cases (single-batch and variable-length multi-batch) pass on both ends at
        the operator's documented 0.005 relative gate; bitwise agreement and max abs error are
        recorded per output.
    """
    run_paired(request, record_property, Path(__file__).with_name("sli_kl_paired.py"),
               "sparse_lightning_indexer_kl_loss_grad", {"atk": 2})
