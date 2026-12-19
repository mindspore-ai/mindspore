#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Legacy Variable compatibility and the Adapter autograd execution engine."""
import logging
from msadapter import Tensor
from mindspore._c_expression import run_backward
from mindspore.graph.api import _pynative_executor


class ImperativeEngine():
    run_backward = run_backward

    @staticmethod
    def queue_callback(callback):
        """Queue a callback on the current backward task, after gradient computation."""
        return _pynative_executor.queue_backward_final_callback(callback)


class Variable(Tensor):
    """Deprecated Tensor wrapper exposing the autograd execution engine."""

    _execution_engine = ImperativeEngine()
    def __new__(cls, data, requires_grad=None, volatile=None):
        logging.warning("The Variable API has been deprecated, use Tensor instead.")
        obj = Tensor.__new__(cls)
        return obj

    def __init__(self, data, requires_grad=None, volatile=None):
        if volatile:
            logging.warning(
                "UserWarning:volatile was removed (Variable.volatile is always False), "
                "please use with msadapter.no_grad() instead.")
        Tensor.__init__(self, data, requires_grad=requires_grad)
