"""Define option types and reduction operators for distributed collectives."""

from datetime import timedelta
from enum import IntEnum
from numbers import Integral
from typing import Optional

from msadapter import Tensor


class _SupplementBase:
    def __del__(self):
        pass


class NCCLPreMulSumSupplement(_SupplementBase):
    """Store the scalar or tensor factor for a premultiplied sum."""

    def __init__(self, factor):
        if isinstance(factor, float):
            self.double_factor = factor
            self.tensor_factor = None
        elif isinstance(factor, Tensor):
            self.double_factor = 0.0
            assert factor.numel() == 1, "Tensor must have exactly one element."
            self.tensor_factor = factor
        else:
            raise ValueError("factor must be either a float or a Tensor")


class ReduceOp:
    """Represent a collective reduction operation and expose its PyTorch enum."""

    class RedOpType(IntEnum):
        """Reduction operation values exposed by PyTorch's c10d API."""

        SUM = 0
        AVG = 1
        PRODUCT = 2
        MIN = 3
        MAX = 4
        BAND = 5
        BOR = 6
        BXOR = 7
        PREMUL_SUM = 8

    SUM = 'sum'
    AVG = 1
    PRODUCT = 'prod'
    MIN = 'min'
    MAX = 'max'
    BAND = 5  # Bitwise AND
    BOR = 6   # Bitwise OR
    BXOR = 7  # Bitwise XOR
    PREMUL_SUM = 8  # Multiply by a user-supplied constant before summing.
    UNUSED = 9

    def __init__(self, op: Optional[int] = None, supplement: Optional[_SupplementBase] = None):
        if op is None:
            self.op = self.SUM
        else:
            if op == self.PREMUL_SUM:
                raise ValueError("Use `make_ncc_premul_sum` to create an instance of ReduceOp with PREMUL_SUM")
            self.op = op

        if supplement:
            self.supplement = supplement
        else:
            self.supplement = None

    def __eq__(self, other):
        if isinstance(other, int):
            return self.op == other
        if isinstance(other, ReduceOp):
            return self.op == other.op
        return False

    def __int__(self):
        return self.op


_RED_OP_TYPE_TO_PUBLIC = {
    ReduceOp.RedOpType.SUM: ReduceOp.SUM,
    ReduceOp.RedOpType.AVG: ReduceOp.AVG,
    ReduceOp.RedOpType.PRODUCT: ReduceOp.PRODUCT,
    ReduceOp.RedOpType.MIN: ReduceOp.MIN,
    ReduceOp.RedOpType.MAX: ReduceOp.MAX,
    ReduceOp.RedOpType.BAND: ReduceOp.BAND,
    ReduceOp.RedOpType.BOR: ReduceOp.BOR,
    ReduceOp.RedOpType.BXOR: ReduceOp.BXOR,
    ReduceOp.RedOpType.PREMUL_SUM: ReduceOp.PREMUL_SUM,
}


def _normalize_reduce_op(op):
    """Unwrap ReduceOp and map RedOpType values to the existing public values."""
    if isinstance(op, ReduceOp):
        op = op.op
    if isinstance(op, ReduceOp.RedOpType):
        return _RED_OP_TYPE_TO_PUBLIC[op]
    return op


def _reduce_op_to_native(op):
    """Convert supported reduction values to MindSpore collective names."""
    op = _normalize_reduce_op(op)
    if isinstance(op, Integral) and not isinstance(op, bool):
        if op == ReduceOp.AVG:
            return 'avg'
        raise ValueError(f"Unsupported reduction operation: {op}")
    if not isinstance(op, str):
        raise TypeError("Reduction operation must be a ReduceOp or a supported reduction value")
    if op not in ('sum', 'avg', 'prod', 'min', 'max'):
        raise ValueError(f"Unsupported reduction operation: {op}")
    return op


def make_ncc_premul_sum(factor):
    rop = ReduceOp()
    rop.op = ReduceOp.PREMUL_SUM
    rop.supplement = NCCLPreMulSumSupplement(factor)
    return rop


kUnsetTimeout = timedelta(milliseconds=-1)


class BroadcastOptions:
    def __init__(self):
        self.rootRank = 0
        self.rootTensor = 0
        self.timeout = kUnsetTimeout
        self.asyncOp = True


class AllreduceOptions:
    def __init__(self):
        self.reduceOp = ReduceOp.SUM
        self.timeout = kUnsetTimeout
        self.sparseIndices = None


class AllreduceCoalescedOptions(AllreduceOptions):
    pass


class ReduceOptions:
    def __init__(self):
        self.reduceOp = ReduceOp.SUM
        self.rootRank = 0
        self.rootTensor = 0
        self.timeout = kUnsetTimeout


class AllgatherOptions:
    def __init__(self):
        self.timeout = kUnsetTimeout
        self.asyncOp = True


class GatherOptions:
    def __init__(self):
        self.rootRank = 0
        self.timeout = kUnsetTimeout


class ScatterOptions:
    def __init__(self):
        self.rootRank = 0
        self.timeout = kUnsetTimeout
        self.asyncOp = True


class ReduceScatterOptions:
    def __init__(self):
        self.reduceOp = ReduceOp.SUM
        self.timeout = kUnsetTimeout
        self.asyncOp = True


class AllToAllOptions:
    def __init__(self):
        self.timeout = kUnsetTimeout
        self.asyncOp = True  # pylint: disable=invalid-name


class BarrierOptions:
    def __init__(self):
        self.device_ids = []
        self.timeout = kUnsetTimeout
        self.device = None


class DistributedBackendOptions:
    def __init__(self, store, group_rank, group_size, timeout, group_id, global_ranks_in_group):
        self.store = store
        self.group_rank = group_rank
        self.group_size = group_size
        self.timeout = timeout
        self.group_id = group_id
        self.global_ranks_in_group = global_ranks_in_group
