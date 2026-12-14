#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Legacy Variable compatibility and the Adapter autograd execution engine."""
import logging
import operator

from msadapter import Tensor
from msadapter._bind import get_default_dtype
from mindspore._c_expression import run_backward
from mindspore.graph.api import _pynative_executor


class ImperativeEngine():
    run_backward = run_backward

    @staticmethod
    def queue_callback(callback):
        """Queue a callback on the current backward task, after gradient computation."""
        return _pynative_executor.queue_backward_final_callback(callback)


def _parse_legacy_flag(value, name):
    try:
        flag = operator.index(value)
    except TypeError as error:
        raise TypeError(f"Variable '{name}' must be an integer") from error
    if not 0 <= flag <= 255:
        raise OverflowError(f"Variable '{name}' is outside the unsigned byte range")
    return bool(flag)


class Variable(Tensor):
    """Deprecated Tensor wrapper exposing the autograd execution engine."""

    _execution_engine = ImperativeEngine()

    def __new__(cls, data=None, requires_grad=False, volatile=False):
        logging.warning("The Variable API has been deprecated, use Tensor instead.")
        requires_grad = _parse_legacy_flag(requires_grad, "requires_grad")
        volatile = _parse_legacy_flag(volatile, "volatile")
        if volatile:
            logging.warning(
                "UserWarning:volatile was removed (Variable.volatile is always False), "
                "please use with msadapter.no_grad() instead.")
            if requires_grad:
                raise ValueError("Variable cannot be volatile and require gradients at the same time.")
        if data is None:
            data = Tensor([], dtype=get_default_dtype(), device="CPU")
        elif not isinstance(data, Tensor):
            raise TypeError(f"Variable data must be a Tensor, but got {type(data).__name__}.")
        return Tensor._make_subclass(cls, data, requires_grad)  # pylint: disable=protected-access
