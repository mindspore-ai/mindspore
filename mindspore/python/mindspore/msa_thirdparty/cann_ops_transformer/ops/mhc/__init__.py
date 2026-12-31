"""CANN transformer MHC (Micro Head Compression / multi-head compression) operators."""

from .block_attention_residuals_grad import block_attention_residuals_backward, block_attention_residuals_grad
from .mhc_pre_sinkhorn import mhc_pre_sinkhorn
from .mhc_post import mhc_post
from .text_gated_residual import text_gated_residual
from .mhc_post_backward import mhc_post_backward

__all__ = ['block_attention_residuals_backward',
 'block_attention_residuals_grad',
 'mhc_pre_sinkhorn',
 'mhc_post',
 'mhc_post_backward',
 'text_gated_residual']
