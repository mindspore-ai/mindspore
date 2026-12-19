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
"""CPU contracts for backward callbacks and mutation of Tensor hooks."""

# The compatibility contract intentionally uses Variable's execution engine.
# pylint: disable=protected-access
import gc
import unittest
import weakref

import numpy as np

import mindspore as ms
from mindspore import msadapter as msa


class TestAutogradCallbacks(unittest.TestCase):
    """Exercise the real backward engine without distributed setup."""

    @classmethod
    def setUpClass(cls):
        ms.set_device("CPU")

    def test_callback_outside_backward(self):
        """
        Feature: Backward final callbacks.
        Description: Queue a callback without an active backward task.
        Expectation: Registration raises and does not execute the callback.
        """
        events = []
        with self.assertRaisesRegex(RuntimeError, "during backward pass"):
            msa.autograd.Variable._execution_engine.queue_callback(lambda: events.append("unexpected"))
        self.assertEqual(events, [])

    def test_callback_fifo_and_append(self):
        """
        Feature: Backward final callbacks.
        Description: Append callbacks during final callback execution for two separate backward tasks.
        Expectation: All callbacks run once in FIFO order after gradients are available, without stale callbacks.
        """
        queue = msa.autograd.Variable._execution_engine.queue_callback

        def run_round():
            events = []
            x = msa.tensor([1.0], requires_grad=True)

            def first():
                np.testing.assert_array_equal(x.grad.asnumpy(), [2.0])
                events.append("first")
                for index in range(32):
                    queue(lambda index=index: events.append(index))

            def hook(grad):
                events.append("hook")
                queue(first)
                queue(lambda: events.append("second"))
                self.assertEqual(events, ["hook"])
                return grad

            handle = x.register_hook(hook)
            try:
                (x * 2).sum().backward()
                self.assertEqual(events, ["hook", "first", "second", *range(32)])
            finally:
                handle.remove()

        run_round()
        run_round()

    def test_callback_exception_isolation(self):
        """
        Feature: Backward final callback failure.
        Description: Raise in a callback before another pending callback, then run a new backward task.
        Expectation: The error propagates, pending captures are released, and the next task is isolated.
        """
        queue = msa.autograd.Variable._execution_engine.queue_callback
        events = []
        references = []

        class Payload:
            """Object owned only by a pending callback after the hook returns."""

        def fail():
            raise RuntimeError("callback sentinel")

        def hook(grad):
            payload = Payload()
            references.append(weakref.ref(payload))
            queue(fail)
            queue(lambda captured=payload: events.append(captured))
            return grad

        x = msa.tensor([1.0], requires_grad=True)
        handle = x.register_hook(hook)
        try:
            with self.assertRaisesRegex(RuntimeError, "callback sentinel"):
                (x * 2).sum().backward()
        finally:
            handle.remove()
        gc.collect()
        self.assertEqual(len(references), 1)
        self.assertIsNone(references[0]())
        y = msa.tensor([1.0], requires_grad=True)
        (y * 3).sum().backward()
        np.testing.assert_array_equal(y.grad.asnumpy(), [3.0])
        self.assertEqual(events, [])

    def test_callback_nested_backward(self):
        """
        Feature: Backward task isolation.
        Description: A final callback runs a nested backward task with its own final callback.
        Expectation: Inner callbacks complete before the next outer callback and both gradients are correct.
        """
        queue = msa.autograd.Variable._execution_engine.queue_callback
        events = []

        def inner_hook(grad):
            queue(lambda: events.append("inner"))
            return grad

        def nested():
            with msa.enable_grad():
                inner = msa.tensor([1.0], requires_grad=True)
                handle = inner.register_hook(inner_hook)
                try:
                    (inner * 3).sum().backward()
                    np.testing.assert_array_equal(inner.grad.asnumpy(), [3.0])
                finally:
                    handle.remove()

        def outer_hook(grad):
            queue(nested)
            queue(lambda: events.append("outer"))
            return grad

        outer = msa.tensor([1.0], requires_grad=True)
        handle = outer.register_hook(outer_hook)
        try:
            (outer * 2).sum().backward()
            np.testing.assert_array_equal(outer.grad.asnumpy(), [2.0])
            self.assertEqual(events, ["inner", "outer"])
        finally:
            handle.remove()

    def test_hook_self_removal(self):
        """
        Feature: Tensor hook lifetime.
        Description: A hook removes itself and returns a modified gradient, then backward runs again.
        Expectation: The current call completes safely and subsequent backward no longer invokes the hook.
        """
        x = msa.tensor([1.0], requires_grad=True)
        y = x * 2
        events = []

        def hook(grad):
            handle.remove()
            handle.remove()
            events.append("hook")
            return grad * 3

        handle = y.register_hook(hook)
        try:
            y.sum().backward(retain_graph=True)
            np.testing.assert_array_equal(x.grad.asnumpy(), [6.0])
            x.grad = None
            y.sum().backward()
            np.testing.assert_array_equal(x.grad.asnumpy(), [2.0])
            self.assertEqual(events, ["hook"])
        finally:
            handle.remove()

    def test_hook_snapshot_mutation(self):
        """
        Feature: Tensor hook iteration.
        Description: A hook removes current and later hooks and registers another hook during execution.
        Expectation: The original ordered snapshot runs now and only the new hook runs on the next invocation.
        """
        x = msa.tensor([1.0], requires_grad=True)
        y = x * 2
        events = []
        handles = []

        def third(grad):
            events.append("third")
            return grad * 5

        def first(grad):
            events.append("first")
            handles[0].remove()
            handles[1].remove()
            handles.append(y.register_hook(third))
            return grad * 2

        def second(grad):
            events.append("second")
            return grad * 3

        handles.extend([y.register_hook(first), y.register_hook(second)])
        try:
            y.sum().backward(retain_graph=True)
            self.assertEqual(events, ["first", "second"])
            np.testing.assert_array_equal(x.grad.asnumpy(), [12.0])
            x.grad = None
            y.sum().backward()
            self.assertEqual(events, ["first", "second", "third"])
            np.testing.assert_array_equal(x.grad.asnumpy(), [10.0])
        finally:
            for handle in handles:
                handle.remove()

    def test_removed_hook_released_on_exception(self):
        """
        Feature: Tensor hook exception cleanup.
        Description: The executing hook removes itself and raises an exception.
        Expectation: The exception propagates, the hook is released, and a later task computes gradients normally.
        """
        handles = []

        def hook(_grad):
            handles[0].remove()
            raise RuntimeError("hook sentinel")

        x = msa.tensor([1.0], requires_grad=True)
        reference = weakref.ref(hook)
        handles.append(x.register_hook(hook))
        del hook
        try:
            with self.assertRaisesRegex(RuntimeError, "hook sentinel"):
                (x * 2).sum().backward()
        finally:
            handles[0].remove()
        gc.collect()
        self.assertIsNone(reference())
        y = msa.tensor([1.0], requires_grad=True)
        (y * 3).sum().backward()
        np.testing.assert_array_equal(y.grad.asnumpy(), [3.0])
