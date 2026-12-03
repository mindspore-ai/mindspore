"""Namespace for CANN transformer operator adapters."""

from .attention_residuals import block_attention_residuals
from .mhc import block_attention_residuals_backward, block_attention_residuals_grad

__all__ = ['block_attention_residuals',
 'block_attention_residuals_backward',
 'block_attention_residuals_grad']
