"""CANN transformer compatibility package."""

from .ops.attention_residuals import block_attention_residuals
from .ops import block_attention_residuals_backward, block_attention_residuals_grad
from .ops.lightning_indexer import lightning_indexer
from .ops.attention.lightning_indexer_v2.lightning_indexer_metadata import lightning_indexer_metadata
from .ops.attention.pool_key_indexer import pool_key_indexer
from .ops.sparse_flash_attention_grad import sparse_flash_attention_grad
from .ops import mhc_pre_sinkhorn
from .ops.mhc_pre_sinkhorn_backward import mhc_pre_sinkhorn_backward
from .ops import mhc_post
from .ops import mhc_post_backward

__all__ = ['block_attention_residuals',
 'block_attention_residuals_backward',
 'block_attention_residuals_grad',
 'lightning_indexer',
 'lightning_indexer_metadata',
 'pool_key_indexer',
 'sparse_flash_attention_grad',
 'mhc_pre_sinkhorn',
 'mhc_pre_sinkhorn_backward',
 'mhc_post',
 'mhc_post_backward']
