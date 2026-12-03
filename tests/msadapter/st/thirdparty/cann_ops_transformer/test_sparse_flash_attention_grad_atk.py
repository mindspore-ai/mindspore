"""Paired SparseFlashAttentionGrad acceptance against the real torch_npu entry."""
from pathlib import Path

from common.runner import run_paired

# Same fixed cases as sfa_grad_paired.CASES; the runner re-checks the manifest.
GROUPS = {"bsnd_no_sink": 4, "bsnd_kv_merge": 2, "tnd_rope": 2}


def test_sparse_flash_attention_grad_atk(request, record_property):
    """
    Feature: SparseFlashAttentionGrad paired third-party accuracy on A2/A5.
    Description: Run the fixed case set through real cann_ops_transformer + torch_npu and MSAdapter
        on the same saved inputs.
    Expectation: A2 compares all 8 outputs. A5 compares 6 outputs and checks the 2
        block-size-8 native RuntimeErrors on both backends. Numeric checks retain the
        per-dtype ATK-derived rtol and measured kernel-noise-floor atol.
    """
    run_paired(request, record_property, Path(__file__).with_name("sfa_grad_paired.py"),
               "sparse_flash_attention_grad", GROUPS)
