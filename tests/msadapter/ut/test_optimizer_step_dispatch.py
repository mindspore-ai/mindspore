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
"""Regression tests for optimizer step hook dispatch."""

import unittest
from unittest.mock import patch

from tests.mark_utils import arg_mark

import mindspore as ms
from mindspore import msadapter as msa
from mindspore.msadapter.optim import optimizer


class _Step(optimizer.Optimizer):
    """Run a closure without updating any parameters."""

    def step(self, closure=None):
        return closure() if closure is not None else None


class TestStepHooks(unittest.TestCase):
    """Check dispatch across instances and error paths."""

    def setUp(self):
        ms.set_device("CPU")

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
    def test_profile_hook_step(self):
        """
        Feature: PyTorch-compatible optimizer step wrapping.
        Description: Construct two instances of a fresh optimizer and run the second one's step.
        Expectation: The class is wrapped once and the step runs inside the named profiler context.
        """
        class ProfiledStep(optimizer.Optimizer):
            """Define a fresh step independent of other tests."""

            def step(self, closure=None):
                return closure()

        original = ProfiledStep.step
        with patch.object(ProfiledStep, "profile_hook_step", wraps=ProfiledStep.profile_hook_step) as wrap:
            first, second = [ProfiledStep([msa.nn.Parameter(msa.ones(1))], {}) for _ in range(2)]
            wrap.assert_called_once_with(original)
        self.assertIs(first.step.__func__, second.step.__func__)
        with patch.object(optimizer.profiler, "record_function") as record:
            context = record.return_value
            self.assertEqual(second.step(lambda: context.__enter__.call_count), 1)
            record.assert_called_once_with("Optimizer.step#ProfiledStep.step")
            context.__exit__.assert_called_once_with(None, None, None)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
    def test_step_order(self):
        """
        Feature: Optimizer step pre-hooks and post-hooks.
        Description: Register global and local hooks and rewrite arguments on one instance.
        Expectation: Only the selected instance sees local hooks and each hook runs once.
        """
        events = []
        first, second = [_Step([msa.nn.Parameter(msa.ones(1))], {}) for _ in range(2)]

        def loss():
            return 2

        def modify(owner, args, kwargs):
            self.assertIs(owner, first)
            self.assertEqual(args, (owner,))
            self.assertEqual(kwargs, {"closure": loss})
            events.append("pre")
            return args, {"closure": lambda: loss() * 2}

        handles = [
            optimizer.register_optimizer_step_pre_hook(lambda *_: events.append("global pre")),
            optimizer.register_optimizer_step_post_hook(lambda *_: events.append("global post")),
            first.register_step_pre_hook(modify),
            first.register_step_post_hook(lambda *_: events.append("post")),
        ]
        try:
            self.assertEqual(first.step(closure=loss), 4)
            self.assertEqual(second.step(closure=loss), 2)
            self.assertEqual(events, ["global pre", "pre", "post", "global post", "global pre", "global post"])
        finally:
            for handle in handles:
                handle.remove()
        events.clear()
        self.assertEqual(first.step(closure=loss), 2)
        self.assertFalse(events)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
    def test_step_hooks_after_restore(self):
        """
        Feature: Optimizer step hooks after deserialization.
        Description: Restore a fresh class without calling __init__ and replace a positional closure.
        Expectation: Both hooks run once and the post-hook sees the replacement passed to step.
        """
        # A previously constructed optimizer class would already have a wrapped step.
        class RestoredStep(optimizer.Optimizer):
            """Use a fresh step method on each test run."""

            def step(self, closure=None):
                return closure()

        def original():
            return 2

        def replacement():
            return 4

        events = []
        opt = object.__new__(RestoredStep)
        opt.__setstate__({"defaults": {}, "state": {}, "param_groups": []})

        def modify(owner, args, kwargs):
            events.append(("pre", owner, args, kwargs))
            return (owner, replacement), kwargs

        opt.register_step_pre_hook(modify)
        opt.register_step_post_hook(lambda owner, args, kwargs: events.append(("post", owner, args, kwargs)))
        opt.__setstate__(opt.__getstate__())
        with optimizer.register_optimizer_step_pre_hook(lambda *_: events.append("global pre")), \
                optimizer.register_optimizer_step_post_hook(lambda *_: events.append("global post")):
            self.assertEqual(opt.step(original), 4)
        self.assertEqual(events, [
            "global pre", ("pre", opt, (opt, original), {}), ("post", opt, (opt, replacement), {}), "global post"
        ])

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
    def test_failure_skips_post_hook(self):
        """
        Feature: Optimizer failure handling.
        Description: Raise in step and return an invalid pre-hook result.
        Expectation: Neither failure triggers a successful-step notification.
        """
        opt = _Step([msa.nn.Parameter(msa.ones(1))], {})
        events = []

        def fail():
            raise ValueError("step failed")

        opt.register_step_post_hook(lambda *_: events.append("post"))
        with self.assertRaises(ValueError):
            opt.step(fail)
        opt.register_step_pre_hook(lambda *_: 1)
        with self.assertRaises(RuntimeError):
            opt.step()
        self.assertFalse(events)
