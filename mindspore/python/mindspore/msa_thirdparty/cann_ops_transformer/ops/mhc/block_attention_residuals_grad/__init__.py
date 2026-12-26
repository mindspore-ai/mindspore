"""CANN transformer block attention residuals gradient operator."""

from .block_attention_residuals_backward import block_attention_residuals_backward, block_attention_residuals_grad

__all__ = ["block_attention_residuals_backward", "block_attention_residuals_grad"]
