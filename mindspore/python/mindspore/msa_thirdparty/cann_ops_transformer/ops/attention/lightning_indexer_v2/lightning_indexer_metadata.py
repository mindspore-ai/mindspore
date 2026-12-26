"""MindSpore bridge for the upstream LightningIndexerV2 metadata operator."""


def _layout(value, name):
    """Apply the upstream default and reject values the native op does not declare."""
    value = "BSND" if value is None else value
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    allowed = ("BSND", "TND") if name == "layout_q" else ("BSND", "TND", "PA_BBND")
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
    return value


def _optional_tensor(value, name):
    """Keep absent descriptors as None and reject non-Tensor or non-rank-1 inputs."""
    if value is None:
        return None
    if not hasattr(value, "asnumpy"):
        raise TypeError(f"{name} must be a Tensor or None, got {type(value).__name__}")
    if len(value.shape) != 1:
        raise ValueError(f"{name} must be rank-1, got rank {len(value.shape)}")
    return value


def lightning_indexer_metadata(num_heads_q, num_heads_k, head_dim, topk, *, cu_seqlens_q=None, cu_seqlens_k=None,
                               seqused_q=None, seqused_k=None, cmp_residual_k=None, batch_size=0, max_seqlen_q=-1,
                               max_seqlen_k=-1, layout_q="BSND", layout_k="BSND", mask_mode=0, cmp_ratio=1):
    r"""Generate the lightning indexer load-balancing metadata on an Ascend AI CPU.

    This is the upstream ``cann_ops_transformer.lightning_indexer_metadata``
    pre-operator: it does not compute attention itself, it plans the
    (core, batch, head, block) work ranges consumed by ``lightning_indexer``.

    Note:
        Only Ascend PyNative execution is supported. This interface is
        deterministic and has no autograd rule. It requires a CANN release that
        ships the ops-transformer ``LightningIndexerV2Metadata`` AI CPU operator;
        the Python ``cann_ops_transformer`` package alone does not supply that
        kernel. The shared MSAdapter bridge is prebuilt with Ascend MindSpore and
        loaded on first use, never JIT-compiled.

    Args:
        num_heads_q (int): number of query heads, currently ``[1, 64]``.
        num_heads_k (int): number of key heads, currently only ``1``.
        head_dim (int): attention head dimension, currently only ``128``.
        topk (int): retained key tokens per query token, currently ``[1, 8192]``.

    Keyword Args:
        cu_seqlens_q (Tensor, optional): int32 ``(B+1,)`` packed query offsets.
            Required when ``layout_q`` is ``TND``. Default: ``None``.
        cu_seqlens_k (Tensor, optional): int32 ``(B+1,)`` packed key offsets.
            Required when ``layout_k`` is ``TND``. Default: ``None``.
        seqused_q (Tensor, optional): int32 ``(B,)`` real query lengths.
            Default: ``None``.
        seqused_k (Tensor, optional): int32 ``(B,)`` real key lengths.
            Default: ``None``.
        cmp_residual_k (Tensor, optional): int32 ``(B,)`` compressed-key
            remainder; required when ``cmp_ratio != 1`` and ``mask_mode == 3``.
            Default: ``None``.
        batch_size (int, optional): batch count; ``0`` lets the native operator
            derive it from the descriptors. Default: ``0``.
        max_seqlen_q (int, optional): longest query sequence; ``-1`` means any
            length. Default: ``-1``.
        max_seqlen_k (int, optional): longest key sequence; ``-1`` means any
            length. Default: ``-1``.
        layout_q (str, optional): ``"BSND"`` or ``"TND"``. Default: ``"BSND"``.
        layout_k (str, optional): ``"BSND"``, ``"TND"`` or ``"PA_BBND"``.
            Default: ``"BSND"``.
        mask_mode (int, optional): ``0`` no mask, ``3`` right-down causal sparse
            mask. Default: ``0``.
        cmp_ratio (int, optional): key compression ratio in ``[1, 128]``.
            Default: ``1``.

    Returns:
        Tensor, int32 metadata descriptor whose element count matches the
        installed ops-transformer component (``(1024,)`` on 9.2.0/9.2.1 and
        ``(2048,)`` on the 9.3.0 release line, including 9.3.0-beta.1;
        their initialized prefixes contain 864 and 1280 elements respectively;
        the pinned source snapshot 0b08075
        declared ``(1024,)`` with an 864-element struct). Only the kernel-defined
        prefix is deterministic contract data; elements past it are never written.

    Raises:
        TypeError: A non-Tensor descriptor or a non-str layout is passed.
        ValueError: A layout outside the native contract, or a non-rank-1
            descriptor.
        RuntimeError: The native operator is unavailable or rejects the
            descriptors.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import numpy as np
        >>> from cann_ops_transformer import lightning_indexer_metadata
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> metadata = lightning_indexer_metadata(
        ...     1, 1, 128, 64, batch_size=2, max_seqlen_q=4,
        ...     max_seqlen_k=128, layout_q="BSND", layout_k="BSND")
        >>> metadata.dtype == ms.int32
        True
    """
    num_heads_q = int(num_heads_q)
    num_heads_k = int(num_heads_k)
    head_dim = int(head_dim)
    topk = int(topk)
    batch_size = 0 if batch_size is None else int(batch_size)
    max_seqlen_q = -1 if max_seqlen_q is None else int(max_seqlen_q)
    max_seqlen_k = -1 if max_seqlen_k is None else int(max_seqlen_k)
    layout_q = _layout(layout_q, "layout_q")
    layout_k = _layout(layout_k, "layout_k")
    mask_mode = 0 if mask_mode is None else int(mask_mode)
    cmp_ratio = 1 if cmp_ratio is None else int(cmp_ratio)
    cu_seqlens_q = _optional_tensor(cu_seqlens_q, "cu_seqlens_q")
    cu_seqlens_k = _optional_tensor(cu_seqlens_k, "cu_seqlens_k")
    seqused_q = _optional_tensor(seqused_q, "seqused_q")
    seqused_k = _optional_tensor(seqused_k, "seqused_k")
    cmp_residual_k = _optional_tensor(cmp_residual_k, "cmp_residual_k")

    # Validate first, then import: contract errors stay independent of whether the
    # prebuilt bridge is installed, and the bridge only loads for a real call.
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().cann_ops_transformer.lightning_indexer_metadata(
        cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, cmp_residual_k, num_heads_q, num_heads_k, head_dim, topk,
        batch_size, max_seqlen_q, max_seqlen_k, layout_q, layout_k, mask_mode, cmp_ratio)


__all__ = ["lightning_indexer_metadata"]
