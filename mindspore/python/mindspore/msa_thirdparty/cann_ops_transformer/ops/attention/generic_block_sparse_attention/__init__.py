"""Upstream cann_ops_transformer.ops.attention.generic_block_sparse_attention module."""

from .generic_block_sparse_attention import (
    MaskMode,
    QuantMode,
    ResidualBlockMode,
    generic_block_sparse_attention,
    generic_block_sparse_attention_metadata,
)

__all__ = ["MaskMode", "QuantMode", "ResidualBlockMode", "generic_block_sparse_attention",
           "generic_block_sparse_attention_metadata"]
