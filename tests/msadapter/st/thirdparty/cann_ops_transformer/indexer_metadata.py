"""Metadata inputs derived from the same query/key descriptors as Indexer."""

def generate_metadata(function, tensors, case):
    """Call the upstream/MS metadata API with this case's actual lengths."""
    q, k = tensors["q"], tensors["k"]
    packed = case["layout_q"] == "TND"
    batch = case["batch"]
    max_q = max(b - a for a, b in zip(case["cu_seqlens"][0], case["cu_seqlens"][0][1:])) if packed else q.shape[1]
    if packed:
        max_k = max(b - a for a, b in zip(case["cu_seqlens"][1], case["cu_seqlens"][1][1:]))
    elif case["layout_k"] == "PA_BBND":
        max_k = case["pa"]["block_num"] * case["pa"]["block_size"]
    else:
        max_k = k.shape[1]
    return function(case["n1"], case["n2"], 128, case["topk"],
                    cu_seqlens_q=tensors.get("cu_seqlens_q"), cu_seqlens_k=tensors.get("cu_seqlens_k"),
                    seqused_k=tensors.get("seqused_k"), batch_size=batch, max_seqlen_q=max_q,
                    max_seqlen_k=max_k, layout_q=case["layout_q"], layout_k=case["layout_k"],
                    mask_mode=case["mask_mode"], cmp_ratio=case.get("cmp_ratio", 1))
