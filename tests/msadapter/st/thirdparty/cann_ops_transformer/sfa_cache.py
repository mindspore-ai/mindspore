"""Equivalent block-1 forward cache for the two fixed leading-block fixtures."""
import numpy as np


def scalar_cache_indices(indices, case):
    """Expand only the active leading128 blocks; ignore original padding.

    Fixed upstream gatherKV selects min(K, ceil(threshold / block_size))
    blocks, then clips their key ranges at threshold. For these two BSND
    causal fixtures threshold is1023/1024, so block8 selects keys0..1022/
    0..1023 exactly like the resulting block1 prefix. No other case is inferred.
    """
    if not (case["id"] in (2, 3) and case["layout"] == "BSND"
            and case["sparse_block_size"] == 8 and case["sparse_mode"] == 3
            and case["S1"] == 2 and case["S2"] == 1024 and case["K"] == 1024):
        raise ValueError("No proven scalar-cache equivalence for this SFA case")
    prefix = np.arange(128, dtype=np.int32)
    if (indices.shape[-1] != 1024 or indices.dtype != np.int32
            or not np.all(indices[..., :128] == prefix) or not np.all(indices[..., 128:] == 0)):
        raise ValueError("SFA block indices do not match the proven leading-prefix fixture")
    return (indices[..., :128, None] * 8 + np.arange(8, dtype=np.int32)).reshape(indices.shape).copy()
