"""Namespace for FLA NPU Ascend C operator adapters."""

from .causal_conv1d_fn import causal_conv1d_fn, npu_causal_conv1d_fn
from .chunk_kda_fwd_finalize import chunk_kda_fwd_finalize, npu_chunk_kda_fwd_finalize
from .causal_conv1d_bwd import causal_conv1d_bwd, npu_causal_conv1d_bwd
from .chunk_fwd_h import chunk_fwd_h, npu_chunk_fwd_h

__all__ = ['causal_conv1d_fn',
 'chunk_kda_fwd_finalize',
 'npu_causal_conv1d_fn',
 'npu_chunk_kda_fwd_finalize',
 'causal_conv1d_bwd',
 'npu_causal_conv1d_bwd',
 'chunk_fwd_h',
 'npu_chunk_fwd_h']
