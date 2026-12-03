"""CANN transformer compatibility package."""

from .ops.attention_residuals import block_attention_residuals
from .ops import block_attention_residuals_backward, block_attention_residuals_grad
from .ops.lightning_indexer import lightning_indexer

__all__ = ['block_attention_residuals',
 'block_attention_residuals_backward',
 'block_attention_residuals_grad',
 'lightning_indexer']
