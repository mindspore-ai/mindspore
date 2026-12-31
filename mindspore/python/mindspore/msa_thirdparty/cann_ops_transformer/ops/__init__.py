"""Namespace for CANN transformer operator adapters."""

from .attention_residuals import block_attention_residuals
from .mhc import block_attention_residuals_backward, block_attention_residuals_grad
from .lightning_indexer import lightning_indexer
from .attention.lightning_indexer_v2.lightning_indexer_metadata import lightning_indexer_metadata
from .sparse_flash_attention_grad import sparse_flash_attention_grad
from .attention.generic_block_sparse_attention import (
    generic_block_sparse_attention,
    generic_block_sparse_attention_metadata,
)
from .attention.generic_block_sparse_attention_grad import generic_block_sparse_attention_grad
from .mhc import mhc_pre_sinkhorn
from .mhc_pre_sinkhorn_backward import mhc_pre_sinkhorn_backward
from .mhc import mhc_post
from .mhc import mhc_post_backward

__all__ = [
    'block_attention_residuals',
    'block_attention_residuals_backward',
    'block_attention_residuals_grad',
    'lightning_indexer',
    'lightning_indexer_metadata',
    'sparse_flash_attention_grad',
    'generic_block_sparse_attention',
    'generic_block_sparse_attention_metadata',
    'generic_block_sparse_attention_grad',
    'mhc_pre_sinkhorn',
    'mhc_pre_sinkhorn_backward',
    'mhc_post',
    'mhc_post_backward',
]
