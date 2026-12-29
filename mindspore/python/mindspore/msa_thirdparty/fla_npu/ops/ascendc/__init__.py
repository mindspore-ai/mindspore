"""Namespace for FLA NPU Ascend C operator adapters."""

from .causal_conv1d_fn import causal_conv1d_fn, npu_causal_conv1d_fn
from .chunk_kda_fwd_finalize import chunk_kda_fwd_finalize, npu_chunk_kda_fwd_finalize
from .causal_conv1d_bwd import causal_conv1d_bwd, npu_causal_conv1d_bwd
from .chunk_fwd_h import chunk_fwd_h, npu_chunk_fwd_h
from .chunk_gated_delta_rule_bwd_dhu import (chunk_gated_delta_rule_bwd_dhu,
                                             npu_chunk_gated_delta_rule_bwd_dhu)
from .chunk_kda_bwd_finalize import chunk_kda_bwd_finalize, npu_chunk_kda_bwd_finalize
from .chunk_kda_bwd_prepare import chunk_kda_bwd_prepare, npu_chunk_kda_bwd_prepare
from .chunk_kda_bwd_recompute import chunk_kda_bwd_recompute, npu_chunk_kda_bwd_recompute
from .chunk_kda_fwd_prepare import chunk_kda_fwd_prepare, npu_chunk_kda_fwd_prepare

__all__ = ['causal_conv1d_fn',
 'chunk_kda_fwd_finalize',
 'npu_causal_conv1d_fn',
 'npu_chunk_kda_fwd_finalize',
 'causal_conv1d_bwd',
 'npu_causal_conv1d_bwd',
 'chunk_fwd_h',
 'npu_chunk_fwd_h',
 'chunk_gated_delta_rule_bwd_dhu',
 'npu_chunk_gated_delta_rule_bwd_dhu',
 'chunk_kda_bwd_finalize',
 'npu_chunk_kda_bwd_finalize',
 'chunk_kda_bwd_prepare',
 'npu_chunk_kda_bwd_prepare',
 'chunk_kda_bwd_recompute',
 'npu_chunk_kda_bwd_recompute',
 'chunk_kda_fwd_prepare',
 'npu_chunk_kda_fwd_prepare']
