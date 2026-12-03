"""CANN transformer MHC (Micro Head Compression / multi-head compression) operators."""

from .block_attention_residuals_grad import block_attention_residuals_backward, block_attention_residuals_grad

__all__ = ['block_attention_residuals_backward', 'block_attention_residuals_grad']
