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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Adapter device regression for a one-shot backward hook and its final callback."""

# The compatibility contract intentionally uses Variable's execution engine.
# pylint: disable=protected-access
import numpy as np
import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard')
def test_backward_callback_with_self_removing_hook():
    """
    Feature: Backward hook and final callback lifecycle.
    Description: A one-shot Tensor hook removes itself and queues callbacks, including a nested enqueue.
    Expectation: Two backward tasks produce correct gradients and run each final callback once in FIFO order.
    """
    ms.set_device("Ascend")
    queue = msa.autograd.Variable._execution_engine.queue_callback

    def run_round():
        x = msa.tensor([0.25], requires_grad=True)
        y = x * 2
        events = []

        def first():
            np.testing.assert_array_equal(x.grad.asnumpy(), [6.0])
            events.append("first")
            queue(lambda: events.append("last"))

        def hook(grad):
            handle.remove()
            queue(first)
            queue(lambda: events.append("second"))
            return grad * 3

        handle = y.register_hook(hook)
        try:
            y.sum().backward(retain_graph=True)
            assert events == ["first", "second", "last"]
            x.grad = None
            y.sum().backward()
            np.testing.assert_array_equal(x.grad.asnumpy(), [2.0])
            assert events == ["first", "second", "last"]
        finally:
            handle.remove()

    run_round()
    run_round()
