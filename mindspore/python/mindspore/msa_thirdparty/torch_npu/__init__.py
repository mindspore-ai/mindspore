"""Torch NPU adapter that maps torch_npu APIs onto MindSpore operators."""
import torch
from torch.nn.functional import fast_gelu

import mindspore as ms
from mindspore import default_generator
from mindspore import mint
from mindspore import ops
from mindspore.ops import auto_generate as gen
from mindspore.ops import rotary_position_embedding

from . import npu
from .npu._format import Format
from . import _C
from . import profiler
from .atb import (
    npu_reshapecache, npu_pagedattention, npu_selfattention, npu_group_topk, npu_matmul_add_fp32,
    _npu_reshape_and_cache, _npu_reshape_and_cache_siso, _npu_paged_attention, _npu_paged_attention_mla,
    _npu_paged_attention_splitfuse, _npu_rotary_embedding, _npu_flash_attention, _npu_flash_attention_qlens,
    all_gather_matmul, all_gather_matmul_v2, matmul_reduce_scatter, matmul_all_reduce, pure_matmul,
    npu_groupmatmul_add_fp32,
)
from .cann import npu_apply_fused_ema_adamw

unsupported_dtype = []


def npu_moe_token_permute(tokens, indices, num_out_tokens=None, padded_mode=False):
    """Route tokens to experts and return the permutation indices."""
    return _resolve_mint_npu_op("npu_moe_token_permute")(
        tokens, indices, num_out_tokens, padded_mode)


def npu_moe_init_routing(x, row_idx, expert_idx, active_num):
    moe_init_routing = gen.MoeInitRouting()
    return moe_init_routing(x, row_idx, expert_idx, active_num)


def npu_moe_compute_expert_tokens(sorted_experts, num_expert):
    moe_compute_expert_tokens = gen.MoeComputeExpertTokens()
    return moe_compute_expert_tokens(sorted_experts, num_expert)


def npu_moe_finalize_routing(expanded_permuted_rows, skip1, skip2, bias, scales, expanded_src_to_dst_row,
                             export_for_source_row, drop_pad_mode=0):
    if skip1 is not None and bias is not None and scales is not None and \
            export_for_source_row is not None and drop_pad_mode == 0:
        return gen.MoeFinalizeRouting()(expanded_permuted_rows, skip1, skip2, bias, scales,
                                        expanded_src_to_dst_row, export_for_source_row)
    raise RuntimeError("MoeFinalizeRoutingV2 is not currently supported!")


_GROUPED_MATMUL_TENSOR_ONLY_ARGS = (
    "tuning_config", "x_dtype", "weight_dtype", "scale_dtype", "per_token_scale_dtype")


def _legacy_npu_grouped_matmul(x, weight, bias, scale, offset, antiquant_scale, antiquant_offset,
                               per_token_scale, group_list, activation_input, activation_quant_scale,
                               activation_quant_offset, split_item, group_type, group_list_type, act_type,
                               output_dtype):
    """Forward a grad-enabled grouped_matmul call to the legacy V4 path that has a bprop builder."""
    if split_item == 1:
        split_item = 0
    elif split_item == 2:
        split_item = 3
    group_list.data_sync(True)
    return list(gen.grouped_matmul_v4(x, weight, bias, scale, offset, antiquant_scale, antiquant_offset,
                                     per_token_scale, group_list, activation_input, activation_quant_scale,
                                     activation_quant_offset, split_item=split_item, group_type=group_type,
                                     group_list_type=group_list_type, act_type=act_type,
                                     output_dtype=output_dtype))


def _tensor_requires_grad(value):
    """Return whether a tensor or tensor sequence requests gradients."""
    if isinstance(value, (list, tuple)):
        return any(_tensor_requires_grad(item) for item in value)
    return bool(getattr(value, "requires_grad", False))


def _unsupported_grouped_matmul_args(kwargs):
    """Return the Tensor-overload-only grouped_matmul keywords that were set."""
    return [name for name in _GROUPED_MATMUL_TENSOR_ONLY_ARGS if kwargs[name] is not None]


def npu_grouped_matmul(x, weight, *, bias=None, scale=None, offset=None, antiquant_scale=None,
                       antiquant_offset=None, per_token_scale=None, group_list=None, activation_input=None,
                       activation_quant_scale=None, activation_quant_offset=None, split_item=0, group_type=None,
                       group_list_type=0, act_type=0, tuning_config=None, output_dtype=None, x_dtype=None,
                       weight_dtype=None, scale_dtype=None, per_token_scale_dtype=None):
    """Forward grouped_matmul to mint.npu, keeping the differentiable legacy V4 path for training."""
    extra_args = {
        "tuning_config": tuning_config, "x_dtype": x_dtype, "weight_dtype": weight_dtype,
        "scale_dtype": scale_dtype, "per_token_scale_dtype": per_token_scale_dtype,
    }
    grad_requested = torch.is_grad_enabled() and any(_tensor_requires_grad(arg) for arg in (
        x, weight, bias, scale, offset, antiquant_scale, antiquant_offset, per_token_scale,
        activation_input, activation_quant_scale, activation_quant_offset))
    if grad_requested:
        unsupported = _unsupported_grouped_matmul_args(extra_args)
        if unsupported:
            raise ValueError(
                f"For 'npu_grouped_matmul', {', '.join(unsupported)} must be None when gradients are required.")
        if group_list is None or isinstance(group_list, (list, tuple)):
            raise ValueError(
                "For 'npu_grouped_matmul', group_list must be a Tensor when gradients are required.")
        return _legacy_npu_grouped_matmul(
            x, weight, bias, scale, offset, antiquant_scale, antiquant_offset, per_token_scale, group_list,
            activation_input, activation_quant_scale, activation_quant_offset, split_item, group_type,
            group_list_type, act_type, output_dtype)
    list_group_list = isinstance(group_list, (list, tuple))
    if list_group_list:
        unsupported = _unsupported_grouped_matmul_args(extra_args)
        if unsupported:
            raise TypeError(
                f"For 'npu_grouped_matmul', group_list as a list does not accept {', '.join(unsupported)}.")
        extra_args = {}
    return mint.npu.npu_grouped_matmul(
        x, weight, bias=bias, scale=scale, offset=offset, antiquant_scale=antiquant_scale,
        antiquant_offset=antiquant_offset, per_token_scale=per_token_scale, group_list=group_list,
        activation_input=activation_input, activation_quant_scale=activation_quant_scale,
        activation_quant_offset=activation_quant_offset, split_item=split_item, group_type=group_type,
        group_list_type=group_list_type, act_type=act_type, output_dtype=output_dtype, **extra_args)


npu_grouped_matmul.__doc__ = mint.npu.npu_grouped_matmul.__doc__


def npu_rms_norm(x, gamma, epsilon=1e-6):
    return mint.npu.npu_rms_norm(x, gamma, epsilon)


def npu_swiglu(x, dim=-1):
    return mint.npu.npu_swiglu(x, dim)


def npu_add_rms_norm(x1, x2, gamma, epsilon=1e-6):
    return ops.add_rms_norm(x1, x2, gamma, epsilon)


def npu_rotary_mul(x, cos, sin, rotary_mode="half", rotate=None):
    return mint.npu.npu_rotary_mul(x, cos, sin, rotary_mode, rotate)


def npu_rotary_position_embedding(x, cos, sin, mode=0):
    """
    Inputs:
        - **x** (Tensor) - The input tensor.
        - **cos** (Tensor) - The input cos tensor.
        - **sin** (Tensor) - The input sin tensor.
        - **mode** (int) - Optional mode value: 0 rotate half, 1 rotate interleaved.

    Outputs:
        - **y** (Tensor) - The output tensor.

    """
    return rotary_position_embedding(x, cos, sin, mode)


def npu_fusion_attention(query, key, value, head_num, input_layout, pse=None, padding_mask=None, atten_mask=None,
                         scale=1.0, keep_prob=1.0, pre_tockens=2147483647, next_tockens=2147483647,
                         inner_precise=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None,
                         sparse_mode=0, gen_mask_parallel=True, sync=False, softmax_layout="", sink=None,
                         dropout_mask=None, seed=0, offset=0):
    return mint.npu.npu_fusion_attention(query, key, value, head_num, input_layout, pse, padding_mask, atten_mask,
                                         scale, keep_prob, pre_tockens, next_tockens, inner_precise, prefix,
                                         actual_seq_qlen, actual_seq_kvlen, sparse_mode, gen_mask_parallel, sync,
                                         softmax_layout, sink, dropout_mask, seed, offset)


def npu_fusion_attention_grad(query, key, value, dy, head_num, input_layout, *, pse=None, padding_mask=None,
                              atten_mask=None, drop_mask=None, softmax_max=None, softmax_sum=None, softmax_in=None,
                              attention_in=None, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None,
                              keep_prob=1.0, scale_value=1.0, pre_tockens=2147483647, next_tockens=2147483647,
                              inner_precise=0, sparse_mode=0, gen_mask_parallel=True, sync=False, pse_type=1,
                              q_start_idx=None, kv_start_idx=None, seed=1234, offset=0, numels=0):
    """Computes the gradients of the fused attention, see :func:`mindspore.mint.npu.npu_fusion_attention`."""
    output = gen.flash_attention_score_grad_impl(
        query, key, value, dy, pse_shift=pse, padding_mask=padding_mask, atten_mask=atten_mask, drop_mask=drop_mask,
        softmax_max=softmax_max, softmax_sum=softmax_sum, softmax_in=softmax_in, attention_in=attention_in,
        prefix=prefix, actual_seq_qlen=actual_seq_qlen, actual_seq_kvlen=actual_seq_kvlen, head_num=head_num,
        keep_prob=keep_prob, scale_value=scale_value, pre_tokens=pre_tockens, next_tokens=next_tockens,
        inner_precise=inner_precise, input_layout=input_layout, sparse_mode=sparse_mode)
    dq, dk, dv, dpse = output  # pylint: disable=unused-variable

    return dq, dk, dv

adamw_opt = gen.ApplyAdamW()


def npu_apply_adam_w(beta1_power, beta2_power, lr, weight_decay, beta1, beta2,
                     epsilon, grad, max_grad_norm, amsgrad, maximize, out):
    var, m, v = out
    var, m, v = adamw_opt(var, m, v, beta1_power=beta1_power, beta2_power=beta2_power, lr=lr, weight_decay=weight_decay,
                          beta1=beta1, beta2=beta2, epsilon=epsilon, grad=grad, max_grad_norm=max_grad_norm,
                          amsgrad=amsgrad, maximize=maximize)
    return var, m, v


adamw_opt_aclnn = gen.AdamW()


def npu_apply_adam_w_aclnn(param, grad, exp_avg, exp_avg_sq, max_exp_avg_sq, state_step, lr, beta1, beta2,
                           weight_decay, eps, amsgrad, maximize):
    var, m, v = adamw_opt_aclnn(var=param, m=exp_avg, v=exp_avg_sq, max_v=max_exp_avg_sq, gradient=grad,
                                step=state_step, lr=lr, beta1=beta1, beta2=beta2, decay=weight_decay, eps=eps,
                                amsgrad=amsgrad, maximize=maximize)
    return var, m, v


def npu_all_gather_base_mm(
        input_: ms.Tensor,
        x2: ms.Tensor,
        group: str,
        world_size: int,
        bias: None = None,
        gather_index: int = 0,
        gather_output: bool = True,
        comm_turn: int = 0,
) -> None:
    """All-gathers `input_` and applies matmul with `x2`, see ``mindspore.ops.all_gather_matmul``."""
    return ms.ops.all_gather_matmul(
        input_,
        x2,
        group,
        world_size,
        bias=bias,
        gather_index=gather_index,
        gather_output=gather_output,
        comm_turn=comm_turn,
    )


def npu_mm_reduce_scatter_base(
        input_: ms.Tensor,
        x2: ms.Tensor,
        group: str,
        world_size: int,
        reduce_op: str = ops.ReduceOp.SUM,
        bias: None = None,
        comm_turn: int = 0,
) -> None:
    """Applies matmul with `x2` and reduce-scatters the result, see ``mindspore.ops.matmul_reduce_scatter``."""
    return ms.ops.matmul_reduce_scatter(
        input_,
        x2,
        group,
        world_size,
        reduce_op=reduce_op,
        bias=bias,
        comm_turn=comm_turn,
    )


def npu_incre_flash_attention(query, key, value, *, padding_mask=None, atten_mask=None, pse_shift=None,
                              actual_seq_lengths=None, antiquant_scale=None, antiquant_offset=None, block_table=None,
                              dequant_scale1=None, quant_scale1=None, dequant_scale2=None, quant_scale2=None,
                              quant_offset2=None, kv_padding_size=None, num_heads=1, scale_value=1.0,
                              input_layout="BSH", num_key_value_heads=0, block_size=0, inner_precise=1):
    """Increments the flash attention inference, see ``mindspore.ops.incre_flash_attention``."""
    key = [key]
    value = [value]
    output = ops.incre_flash_attention(
        query, key, value, attn_mask=atten_mask, actual_seq_lengths=actual_seq_lengths, pse_shift=pse_shift,
        dequant_scale1=dequant_scale1, quant_scale1=quant_scale1, dequant_scale2=dequant_scale2,
        quant_scale2=quant_scale2, quant_offset2=quant_offset2, antiquant_scale=antiquant_scale,
        antiquant_offset=antiquant_offset, block_table=block_table, num_heads=num_heads, input_layout=input_layout,
        scale_value=scale_value, num_key_value_heads=num_key_value_heads, block_size=block_size,
        inner_precise=inner_precise, kv_padding_size=kv_padding_size
    )
    return output


def npu_prompt_flash_attention(query, key, value, *, pse_shift=None, padding_mask=None, atten_mask=None,
                               actual_seq_lengths=None, deq_scale1=None, quant_scale1=None, deq_scale2=None,
                               quant_scale2=None, quant_offset2=None, num_heads=1, scale_value=1.0,
                               pre_tokens=2147473647, next_tokens=0, input_layout="BSH", num_key_value_heads=0,
                               actual_seq_lengths_kv=None, sparse_mode=0):
    """Applies the prompt flash attention inference, see ``mindspore.ops.prompt_flash_attention``."""
    output = ops.prompt_flash_attention(
        query, key, value, attn_mask=atten_mask, actual_seq_lengths=actual_seq_lengths,
        actual_seq_lengths_kv=actual_seq_lengths_kv, pse_shift=pse_shift, deq_scale1=deq_scale1,
        quant_scale1=quant_scale1, deq_scale2=deq_scale2, quant_scale2=quant_scale2, quant_offset2=quant_offset2,
        num_heads=num_heads, scale_value=scale_value, pre_tokens=pre_tokens, next_tokens=next_tokens,
        input_layout=input_layout, num_key_value_heads=num_key_value_heads, sparse_mode=sparse_mode, inner_precise=1
    )
    return output


def get_npu_format(tensor):
    """Return the backing storage format for NPU tensors.

    Supported base formats are ND, NCHW, NHWC and NCDHW.
    """
    if tensor is not None and not isinstance(tensor, ms.Tensor):
        raise RuntimeError("get_npu_format expects a Tensor")
    if tensor is None:
        raise NotImplementedError("get_npu_format is only available for NPU tensors")

    from mindspore.msa_thirdparty._extension import load_extension

    name = load_extension().get_npu_format(tensor)
    try:
        return Format[name]
    except KeyError as exc:
        raise NotImplementedError(f"Unsupported NPU storage format: {name}") from exc


def npu_format_cast(tensor, acl_format):
    ...


def npu_dropout_gen_mask(size, p, device):
    mask_tensor = ms.ops.zeros(size, dtype=ms.float32)
    mask_tensor.uniform_(from_=0.0, to=1.0, generator=default_generator)
    mask = (mask_tensor < p).astype(ms.float32)
    return mask


def npu_fused_infer_attention_score(query, key, value, *, pse_shift=None, atten_mask=None, actual_seq_lengths=None,
                                    actual_seq_lengths_kv=None, dequant_scale1=None, quant_scale1=None,
                                    dequant_scale2=None, quant_scale2=None, quant_offset2=None, antiquant_scale=None,
                                    antiquant_offset=None, block_table=None, query_padding_size=None,
                                    kv_padding_size=None, key_antiquant_scale=None, key_antiquant_offset=None,
                                    value_antiquant_scale=None, value_antiquant_offset=None, key_shared_prefix=None,
                                    value_shared_prefix=None, actual_shared_prefix_len=None, num_heads=1, scale=1.0,
                                    pre_tokens=2147483647, next_tokens=2147483647, input_layout="BSH",
                                    num_key_value_heads=0, sparse_mode=0, inner_precise=0, block_size=0,
                                    antiquant_mode=0, softmax_lse_flag=False, key_antiquant_mode=0,
                                    value_antiquant_mode=0):
    """Applies the fused inference attention scoring, see ``mindspore.ops.fused_infer_attention_score``."""
    out = ops.fused_infer_attention_score(query, key, value, pse_shift=pse_shift, atten_mask=atten_mask,
                                          actual_seq_lengths=actual_seq_lengths,
                                          actual_seq_lengths_kv=actual_seq_lengths_kv, dequant_scale1=dequant_scale1,
                                          quant_scale1=quant_scale1, dequant_scale2=dequant_scale2,
                                          quant_scale2=quant_scale2, quant_offset2=quant_offset2,
                                          antiquant_scale=antiquant_scale, antiquant_offset=antiquant_offset,
                                          key_antiquant_scale=key_antiquant_scale,
                                          key_antiquant_offset=key_antiquant_offset,
                                          value_antiquant_scale=value_antiquant_scale,
                                          value_antiquant_offset=value_antiquant_offset,
                                          block_table=block_table, query_padding_size=query_padding_size,
                                          kv_padding_size=kv_padding_size, key_shared_prefix=key_shared_prefix,
                                          value_shared_prefix=value_shared_prefix,
                                          actual_shared_prefix_len=actual_shared_prefix_len, num_heads=num_heads,
                                          scale=scale, pre_tokens=pre_tokens, next_tokens=next_tokens,
                                          input_layout=input_layout, num_key_value_heads=num_key_value_heads,
                                          sparse_mode=sparse_mode, inner_precise=inner_precise, block_size=block_size,
                                          antiquant_mode=antiquant_mode, key_antiquant_mode=key_antiquant_mode,
                                          value_antiquant_mode=value_antiquant_mode, softmax_lse_flag=softmax_lse_flag)
    return out


def empty_with_swapped_memory(size: int, dtype=torch.float32, device=None):
    cpu_tensor = torch.empty(size, dtype=dtype, device="CPU")
    # pylint: disable=protected-access
    return cpu_tensor._shared_host_memory_with_device_()


def npu_moe_token_unpermute(permuted_tokens, sorted_indices, probs=None, padded_mode=False, restore_shape=None):
    return mint.npu.npu_moe_token_unpermute(permuted_tokens, sorted_indices, probs, padded_mode, restore_shape)


def _resolve_mint_npu_op(name):
    op = getattr(getattr(mint, "npu", None), name, None)
    if op is None:
        raise RuntimeError(f"mindspore.mint.npu.{name} is not available in the current MindSpore build.")
    return op


def _sync_mint_npu_doc(func, name):
    target = getattr(getattr(mint, "npu", None), name, None)
    if target is not None:
        func.__doc__ = target.__doc__


def npu_sparse_flash_attention(query, key, value, sparse_indices, scale_value, *, block_table=None,
                               actual_seq_lengths_query=None, actual_seq_lengths_kv=None, query_rope=None,
                               key_rope=None, sparse_block_size=1, layout_query="BSND", layout_kv="BSND",
                               sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807,
                               attention_mode=0, return_softmax_lse=False, sinks=None):
    return _resolve_mint_npu_op("npu_sparse_flash_attention")(
        query, key, value, sparse_indices, scale_value, block_table=block_table,
        actual_seq_lengths_query=actual_seq_lengths_query, actual_seq_lengths_kv=actual_seq_lengths_kv,
        query_rope=query_rope, key_rope=key_rope, sparse_block_size=sparse_block_size,
        layout_query=layout_query, layout_kv=layout_kv, sparse_mode=sparse_mode, pre_tokens=pre_tokens,
        next_tokens=next_tokens, attention_mode=attention_mode, return_softmax_lse=return_softmax_lse,
        sinks=sinks)


def npu_sparse_lightning_indexer_grad_kl_loss(
        query, key, query_index, key_index, weights, sparse_indices, softmax_max, softmax_sum,
        scale_value, *, query_rope=None, key_rope=None, actual_seq_qlen=None, actual_seq_klen=None,
        layout='BSND', sparse_mode=3, pre_tokens=9223372036854775807,
        next_tokens=9223372036854775807, sinks=None):
    return _resolve_mint_npu_op("npu_sparse_lightning_indexer_grad_kl_loss")(
        query, key, query_index, key_index, weights, sparse_indices, softmax_max, softmax_sum, scale_value,
        query_rope=query_rope, key_rope=key_rope, actual_seq_qlen=actual_seq_qlen,
        actual_seq_klen=actual_seq_klen, layout=layout, sparse_mode=sparse_mode, pre_tokens=pre_tokens,
        next_tokens=next_tokens, sinks=sinks)


_sync_mint_npu_doc(npu_moe_token_permute, "npu_moe_token_permute")
_sync_mint_npu_doc(npu_sparse_flash_attention, "npu_sparse_flash_attention")
_sync_mint_npu_doc(npu_sparse_lightning_indexer_grad_kl_loss, "npu_sparse_lightning_indexer_grad_kl_loss")
