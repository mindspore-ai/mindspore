from enum import Enum
from ... import ops


class CausalVariant(Enum):
    UPPER_LEFT = 0
    LOWER_RIGHT = 1


class CausalBias:
    def __init__(self, variant: CausalVariant, seq_len_q: int, seq_len_kv: int):
        self.variant = variant
        self.seq_len_q = seq_len_q
        self.seq_len_kv = seq_len_kv
        self._materialize()

    def _materialize(self):
        if self.variant == CausalVariant.UPPER_LEFT:
            mask = ops.triu(ops.ones((self.seq_len_q, self.seq_len_kv)), diagonal=1)
        else:
            mask = ops.tril(ops.ones((self.seq_len_q, self.seq_len_kv)), diagonal=-self.seq_len_q + self.seq_len_kv)
        self._bias = mask.bool()

    def __repr__(self):
        return f"CausalBias(variant={self.variant.name}, seq_len_q={self.seq_len_q}, seq_len_kv={self.seq_len_kv})"

    def to_float(self, dtype=None):
        return self._bias.to(dtype) if dtype else self._bias.float()


def causal_upper_left(seq_len_q: int, seq_len_kv: int) -> CausalBias:
    return CausalBias(CausalVariant.UPPER_LEFT, seq_len_q, seq_len_kv)


def causal_lower_right(seq_len_q: int, seq_len_kv: int) -> CausalBias:
    return CausalBias(CausalVariant.LOWER_RIGHT, seq_len_q, seq_len_kv)
