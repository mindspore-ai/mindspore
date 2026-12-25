"""PyTorch decomposition-table compatibility used by optional FX tracing.

MSAdapter does not currently ship a decomposition registry. Keeping an empty
registry is equivalent to PyTorch returning no registered decomposition for an
operator and lets callers construct a decomposition table without executing or
rewriting an operator incorrectly.
"""
# pylint: disable=redefined-builtin

from collections import defaultdict
from typing import Any, Dict, Iterable


_VALID_TYPES = ("post_autograd", "pre_autograd", "meta")
global_decomposition_table: Dict[str, Dict[Any, Any]] = defaultdict(dict)
decomposition_table = global_decomposition_table["post_autograd"]
pre_autograd_decomposition_table = global_decomposition_table["pre_autograd"]
meta_table = global_decomposition_table["meta"]


def _check_type(type_name: str) -> Dict[Any, Any]:
    if type_name not in _VALID_TYPES:
        raise AssertionError(
            "type must be one of post_autograd, pre_autograd, or meta, "
            f"got {type_name}"
        )
    return global_decomposition_table[type_name]


def register_decomposition(aten_op, registry=None, *, type="post_autograd", unsafe=False):
    """Register a decomposition using the PyTorch decorator contract.

    MSAdapter does not pre-register native decompositions. This helper is kept
    for backend extensions that provide an adapter-native decomposition.
    """
    del unsafe
    _check_type(type)
    table = global_decomposition_table[type] if registry is None else registry

    def decomposition_decorator(fn):
        operators = aten_op if isinstance(aten_op, (tuple, list, set)) else (aten_op,)
        for operator in operators:
            overloads = getattr(operator, "op_overloads", None)
            registered_ops = overloads() if overloads is not None else (operator,)
            for op_overload in registered_ops:
                if op_overload in table:
                    raise RuntimeError(f"duplicate registrations for {op_overload}")
                table[op_overload] = fn
        return fn

    return decomposition_decorator


def get_decompositions(decomp_list: Iterable[Any], type="post_autograd") -> Dict[Any, Any]:
    """Return registered decompositions for the requested operators.

    The return contract follows ``torch._decomp.get_decompositions``. Unknown
    operators are omitted. MSAdapter currently has no built-in entries, so the
    result is empty unless an adapter extension registers an entry explicitly.
    """
    table = _check_type(type)
    decompositions = {}
    for operator in decomp_list:
        if operator in table:
            decompositions[operator] = table[operator]
            continue
        overloads = getattr(operator, "op_overloads", None)
        if overloads is None:
            continue
        for overload in overloads():
            if overload in table:
                decompositions[overload] = table[overload]
    return decompositions


__all__ = [
    "decomposition_table",
    "pre_autograd_decomposition_table",
    "meta_table",
    "global_decomposition_table",
    "register_decomposition",
    "get_decompositions",
]
