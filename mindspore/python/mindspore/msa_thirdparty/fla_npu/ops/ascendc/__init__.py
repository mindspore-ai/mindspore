"""Namespace for FLA NPU Ascend C operator adapters."""

from .chunk_kda_fwd_finalize import chunk_kda_fwd_finalize, npu_chunk_kda_fwd_finalize

__all__ = ['chunk_kda_fwd_finalize', 'npu_chunk_kda_fwd_finalize']
