# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""MindSpore bridge for the native CANN GenericBlockSparseAttentionGrad operator."""

from mindspore import msadapter as torch

from ..generic_block_sparse_attention import MaskMode, QuantMode, ResidualBlockMode  # pylint: disable=unused-import


def _extension():
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().cann_ops_transformer


def _defined_tensor(value, name):
    """Reject non-tensor inputs early; ``None`` stays a legitimate absent optional."""
    if value is None:
        return None
    if not hasattr(value, "asnumpy"):
        raise TypeError(f"{name} must be a Tensor or None, got {type(value).__name__}")
    return value


def _check_layout(value, name):
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _check_block_shape(value):
    """The aclnn contract takes exactly two positive integers as [block_x, block_y]."""
    if isinstance(value, torch.Tensor) or not hasattr(value, "__len__") or len(value) != 2:
        raise ValueError("block_shape is required and must be [block_x, block_y]")
    for item in value:
        if not isinstance(item, int) or isinstance(item, bool) or item <= 0:
            raise ValueError(f"block_shape entries must be positive integers, but got {value!r}")
    return [int(item) for item in value]


def generic_block_sparse_attention_grad(q, k, v, dout, attn_out, softmax_lse, sparse_block_idx, sparse_block_count,
                                        block_shape, *, metadata=None, attn_mask=None, cu_seqlens_q=None,
                                        cu_seqlens_kv=None, seqused_q=None, seqused_kv=None, layout_q="TND",
                                        layout_kv="TND", layout_sparse_pattern=1, softmax_scale=1.0, mask_mode=1,
                                        softmax_precision=0, win_left=-1, win_right=-1, residual_block_mode=0,
                                        is_consistent_topk=False):
    r"""Compute the first-order gradients of the generic block-sparse attention on Ascend.

    This is the raw backward stage of ``generic_block_sparse_attention``. The adapter
    autograd rule only reaches it when the saved forward configuration satisfies the
    native grad contract; run a backward pass directly by calling this entry with
    grad-contract inputs: batched pattern-0 sparse indices, no scheduler metadata or
    attention mask, equal dense Q/KV layouts, precision 0, ``residual_block_mode=1`` and
    a populated FP32 LSE.

    Args:
        q (Tensor): Query of the attention being differentiated, float16 or bfloat16;
            ``layout_q`` and ``layout_kv`` must be the same dense layout (``TND``,
            ``BSND`` or ``BNSD``).
        k (Tensor): Key, same layout family as ``q``.
        v (Tensor): Value. Shape follows ``k``.
        dout (Tensor): Gradient of the attention output; shape follows ``q``.
        attn_out (Tensor): Forward attention output, required by the native backward
            for its internal reductions.
        softmax_lse (Tensor): Forward log-sum-exp tensor; the grad contract requires a
            populated FLOAT32 tensor (an empty placeholder is rejected).
        sparse_block_idx (Tensor): int32 sparse indices in the grad contract's batched
            form: ``layout_sparse_pattern=0`` takes
            ``[B, num_kv_heads, max_q_block_count, max_kv_block_count]``.
        sparse_block_count (Tensor): int32 selected-block counts, shaped
            ``[B, num_kv_heads, max_q_block_count]`` for ``layout_sparse_pattern=0``.
        block_shape (sequence[int]): sparse block size ``[block_x, block_y]``.

    Keyword Args:
        metadata (Tensor, optional): scheduler metadata; the pattern-0 grad contract
            requires ``None``. Default: ``None``.
        attn_mask (Tensor, optional): extra mask; the pattern-0 grad contract requires
            ``None``. Default: ``None``.
        cu_seqlens_q (Tensor, optional): int64 ``[B+1]`` packed query offsets; required
            by ``TND``. Default: ``None``.
        cu_seqlens_kv (Tensor, optional): int64 ``[B+1]`` packed key offsets; required
            by ``TND``. Default: ``None``.
        seqused_q (Tensor, optional): int32 ``[B]`` real query lengths. Default: ``None``.
        seqused_kv (Tensor, optional): int32 ``[B]`` real key lengths. Default: ``None``.
        layout_q (str, optional): query layout. Default: ``"TND"``.
        layout_kv (str, optional): key/value layout. Default: ``"TND"``.
        layout_sparse_pattern (int, optional): sparse tensor layout selector of the
            tensors passed in. The grad contract accepts ``0`` (QSA, batched indices,
            with ``residual_block_mode=1``) or ``1`` (needs the GradMetadata scheduler,
            which this bridge does not expose). Default: ``1``.
        softmax_scale (float, optional): attention scale of the forward pass.
            Default: ``1.0``.
        mask_mode (int, optional): forward mask mode, ``0`` or ``1`` on the pattern-0
            path. Default: ``1`` (causal).
        softmax_precision (int, optional): forward softmax precision; the grad contract
            requires ``0``. Default: ``0``.
        win_left (int, optional): forward window left size. Default: ``-1``.
        win_right (int, optional): forward window right size. Default: ``-1``.
        residual_block_mode (int, optional): trailing-block mode; the pattern-0 grad
            contract requires ``1``. Default: ``0``.
        is_consistent_topk (bool, optional): forward top-k consistency flag. Default: ``False``.

    Returns:
        tuple[Tensor, Tensor, Tensor], gradients of ``q``, ``k`` and ``v`` in that
        order, each following its forward input's shape and dtype.

    Raises:
        TypeError: If a non-tensor is passed where a Tensor (or ``None``) is required.
        ValueError: If ``block_shape`` is malformed.
        RuntimeError: If the shared bridge or the installed CANN operator is
            unavailable, or the native operator rejects the inputs, including the
            chip-specific and grad-contract gates.

    Note:
        Only Ascend PyNative raw backward execution is provided; this gradient stage
        has no autograd rule of its own and higher-order gradients are not covered.
        The keyword arguments must describe the same configuration as the tensors passed
        in; the native operator validates the grad contract itself.
        This build's forward kernel cannot produce the configuration the grad contract
        consumes (its forward-only pattern 4 indices, paged KV and precision 1 differ),
        so the adapter's autograd rule diagnoses unsupported forward configurations
        instead of calling this entry with incompatible tensors. Gradients through
        ``softmax_lse`` are not supported.
        Supported products follow the forward operator: Ascend 950PR/950DT series,
        Atlas A3 and Atlas A2 series per the upstream product table.
        The operator ships with the CANN built-in ops-transformer component; a Python
        wrapping wheel alone does not supply the kernel. The shared MSAdapter bridge is
        prebuilt with MindSpore and loaded on first use.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import numpy as np
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> from cann_ops_transformer import generic_block_sparse_attention_grad
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> t_q, n, d, j = 32, 1, 64, 8
        >>> cu = torch.tensor(np.array([0, t_q], dtype=np.int64))
        >>> q = torch.randn((t_q, n, d), dtype=torch.float16)
        >>> k = torch.randn((t_q, n, d), dtype=torch.float16)
        >>> v = torch.randn((t_q, n, d), dtype=torch.float16)
        >>> dout = torch.randn((t_q, n, d), dtype=torch.float16)
        >>> attn_out = torch.randn((t_q, n, d), dtype=torch.float16)
        >>> lse = torch.randn((t_q, n, 1), dtype=torch.float32)
        >>> idx = torch.zeros((1, n, t_q, j), dtype=torch.int32)
        >>> cnt = torch.full((1, n, t_q), j, dtype=torch.int32)
        >>> dq, dk, dv = generic_block_sparse_attention_grad(
        ...     q, k, v, dout, attn_out, lse, idx, cnt, [1, 16],
        ...     cu_seqlens_q=cu, layout_q="TND", layout_kv="TND",
        ...     layout_sparse_pattern=0, softmax_scale=d ** -0.5, mask_mode=1,
        ...     softmax_precision=0, residual_block_mode=1)
        >>> print(tuple(dq.shape), tuple(dk.shape), tuple(dv.shape))
        (32, 1, 64) (32, 1, 64) (32, 1, 64)
    """
    required = (_defined_tensor(q, "q"), _defined_tensor(k, "k"), _defined_tensor(v, "v"),
                _defined_tensor(dout, "dout"), _defined_tensor(attn_out, "attn_out"),
                _defined_tensor(softmax_lse, "softmax_lse"), _defined_tensor(sparse_block_idx, "sparse_block_idx"),
                _defined_tensor(sparse_block_count, "sparse_block_count"))
    optional = tuple(_defined_tensor(value, name) for name, value in
                     (("metadata", metadata), ("attn_mask", attn_mask), ("cu_seqlens_q", cu_seqlens_q),
                      ("cu_seqlens_kv", cu_seqlens_kv), ("seqused_q", seqused_q), ("seqused_kv", seqused_kv)))
    block_shape = _check_block_shape(block_shape)
    _check_layout(layout_q, "layout_q")
    _check_layout(layout_kv, "layout_kv")
    outputs = _extension().generic_block_sparse_attention_grad(
        q, k, v, dout, attn_out, softmax_lse, sparse_block_idx, sparse_block_count, *optional, block_shape,
        layout_q, layout_kv, int(layout_sparse_pattern), float(softmax_scale), int(mask_mode),
        int(softmax_precision), int(win_left), int(win_right), int(residual_block_mode), bool(is_consistent_topk))
    return tuple(outputs)


__all__ = ["generic_block_sparse_attention_grad", "MaskMode", "QuantMode", "ResidualBlockMode"]
