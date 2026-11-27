import math
from contextlib import contextmanager

_DEFAULT_SPARSE_BLOCK_SIZE = 128


class BlockMask:
    def __init__(
        self,
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        q_num_blocks=None,
        q_indices=None,
        full_q_num_blocks=None,
        full_q_indices=None,
        BLOCK_SIZE=128,
        mask_mod=None,
    ):
        self.kv_num_blocks = kv_num_blocks
        self.kv_indices = kv_indices
        self.full_kv_num_blocks = full_kv_num_blocks
        self.full_kv_indices = full_kv_indices
        self.q_num_blocks = q_num_blocks
        self.q_indices = q_indices
        self.full_q_num_blocks = full_q_num_blocks
        self.full_q_indices = full_q_indices
        self.BLOCK_SIZE = BLOCK_SIZE
        self.mask_mod = mask_mod

    @property
    def seq_lengths(self):
        if hasattr(self, '_seq_lengths'):
            return self._seq_lengths
        return None

    @classmethod
    def from_kv_blocks(
        cls,
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks=None,
        full_kv_indices=None,
        BLOCK_SIZE=128,
        mask_mod=None,
    ):
        return cls(
            kv_num_blocks=kv_num_blocks,
            kv_indices=kv_indices,
            full_kv_num_blocks=full_kv_num_blocks,
            full_kv_indices=full_kv_indices,
            BLOCK_SIZE=BLOCK_SIZE,
            mask_mod=mask_mod,
        )

    def sparsity(self):
        total_blocks = self.kv_num_blocks.sum() + self.full_kv_num_blocks.sum()
        if total_blocks == 0:
            return 0.0
        dense_blocks = self.full_kv_num_blocks.sum()
        return 1.0 - float(dense_blocks / total_blocks)

    def __repr__(self):
        return (
            f"BlockMask(BLOCK_SIZE={self.BLOCK_SIZE}, "
            f"kv_num_blocks.shape={self.kv_num_blocks.shape if self.kv_num_blocks is not None else None}, "
            f"sparsity={self.sparsity():.2%})"
        )


def create_block_mask(
    mask_mod,
    B,
    H,
    Q_LEN,
    KV_LEN,
    device="cpu",
    BLOCK_SIZE=128,
    _compile=False,
):
    import msadapter
    kv_num_blocks = msadapter.zeros((B, H, Q_LEN // BLOCK_SIZE), dtype=msadapter.int64)
    kv_indices = msadapter.zeros((B, H, Q_LEN // BLOCK_SIZE, KV_LEN // BLOCK_SIZE), dtype=msadapter.int64)
    full_kv_num_blocks = msadapter.zeros((B, H, Q_LEN // BLOCK_SIZE), dtype=msadapter.int64)
    full_kv_indices = msadapter.zeros((B, H, Q_LEN // BLOCK_SIZE, KV_LEN // BLOCK_SIZE), dtype=msadapter.int64)

    return BlockMask.from_kv_blocks(
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        full_kv_num_blocks=full_kv_num_blocks,
        full_kv_indices=full_kv_indices,
        BLOCK_SIZE=BLOCK_SIZE,
        mask_mod=mask_mod,
    )


@contextmanager
def flex_attention():
    yield


__all__ = [
    'BlockMask',
    'create_block_mask',
    'flex_attention',
    '_DEFAULT_SPARSE_BLOCK_SIZE',
]
