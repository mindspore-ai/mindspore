"""Upstream cann_ops_transformer.ops.attention.sparse_flash_mla module."""

from .sparse_flash_mla import (
    CmpMaskMode,
    OriMaskMode,
    TopkValueMode,
    sparse_flash_mla,
    sparse_flash_mla_metadata,
)

__all__ = ["OriMaskMode", "CmpMaskMode", "TopkValueMode", "sparse_flash_mla", "sparse_flash_mla_metadata"]
