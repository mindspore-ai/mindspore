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
"""Reduction conversion contracts without allocating tensors or communicating."""

from enum import IntEnum
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from mindspore import msadapter  # Establish the in-tree compatibility package aliases.
from msadapter.distributed.c10d import process_group as pg
from msadapter.distributed.c10d.types import ReduceOp, make_ncc_premul_sum


# These contract tests intentionally exercise private native-boundary helpers.
# pylint: disable=protected-access


class TestReduceOpConversion(unittest.TestCase):
    """Check native arguments and preserve the original operation and work objects."""

    def test_supported_values_and_wrappers(self):
        """
        Feature: Native reduction conversion.
        Description: Convert each supported constant, string and ReduceOp wrapper.
        Expectation: AVG becomes avg, other supported names and public constants stay unchanged.
        """
        self.assertIs(msadapter.distributed.ReduceOp, ReduceOp)
        self.assertEqual(ReduceOp.AVG, 1)
        for value, expected in ((ReduceOp.SUM, 'sum'), (ReduceOp.AVG, 'avg'),
                                (ReduceOp.PRODUCT, 'prod'), (ReduceOp.MIN, 'min'), (ReduceOp.MAX, 'max'),
                                ('avg', 'avg')):
            for operation in (value, ReduceOp(value)):
                with self.subTest(operation=operation):
                    self.assertEqual(pg._reduce_op_to_native(operation), expected)
        self.assertEqual(pg._reduce_op_to_native(ReduceOp()), 'sum')

    def test_integral_values_and_wrappers(self):
        """
        Feature: Integral reduction values.
        Description: Convert NumPy integers and IntEnum values directly and through ReduceOp.
        Expectation: AVG converts to avg, unsupported integers fail, and bool remains invalid.
        """
        class Operation(IntEnum):
            AVG = 1
            UNSUPPORTED = 99

        for value in (np.int32(1), np.int64(1), Operation.AVG):
            for operation in (value, ReduceOp(value)):
                self.assertEqual(pg._reduce_op_to_native(operation), 'avg')
        for value in (np.int32(99), np.int64(99), Operation.UNSUPPORTED):
            for operation in (value, ReduceOp(value)):
                with self.assertRaises(ValueError):
                    pg._reduce_op_to_native(operation)

    def test_work_registry_policy(self):
        """
        Feature: Collective graph-input policy.
        Description: Toggle the policy through the registry and module-level accessors.
        Expectation: The accessor remains callable and returns the stored boolean.
        """
        registry = pg.WorkRegistry()
        with patch.object(pg, 'process_registry', registry):
            self.assertFalse(pg.allow_inflight_collective_as_graph_input())
            for enabled in (True, False):
                pg.set_allow_inflight_collective_as_graph_input(enabled)
                self.assertIs(registry.allow_inflight_collective_as_graph_input(), enabled)
                self.assertIs(pg.allow_inflight_collective_as_graph_input(), enabled)

    def test_unsupported_values(self):
        """
        Feature: Unsupported reduction validation.
        Description: Pass unsupported operation values and premultiplied reductions.
        Expectation: ValueError is raised without treating any operation as SUM.
        """
        for value in (ReduceOp.BAND, ReduceOp.BOR, ReduceOp.BXOR, ReduceOp.UNUSED, 99, 'AVG', 'unknown'):
            for operation in (value, ReduceOp(value)):
                with self.subTest(operation=operation), self.assertRaises(ValueError):
                    pg._reduce_op_to_native(operation)
        with self.assertRaises(ValueError):
            pg._reduce_op_to_native(make_ncc_premul_sum(2.0))

    def test_invalid_types(self):
        """
        Feature: Reduction input type validation.
        Description: Pass bool, float, None and container inputs directly or wrapped.
        Expectation: TypeError is raised, including True and 1.0 which compare equal to AVG.
        """
        for value in (True, False, np.bool_(True), 1.0, [], {}, object()):
            for operation in (value, ReduceOp(value)):
                with self.subTest(operation=operation), self.assertRaises(TypeError):
                    pg._reduce_op_to_native(operation)
        with self.assertRaises(TypeError):
            pg._reduce_op_to_native(None)

    def test_process_group_consumers(self):
        """
        Feature: Consistent conversion at all native reduction boundaries.
        Description: Invoke allreduce, reduce and both scatter forms with mocked native operations.
        Expectation: Converted strings reach native calls, options and returned objects remain unchanged.
        """
        group = pg.ProcessGroup(SimpleNamespace(prefix_='test_group/'), rank=0, size=2)
        tensor, output, work = object(), object(), object()
        cases = (
            ('allreduce', ([tensor],), 'dist_comm_all_reduce_op', lambda op: (tensor, op, 'test_group')),
            ('reduce', ([tensor],), 'reduce', lambda op: (tensor, 0, op, 'test_group')),
            ('reduce_scatter', ([output], [[tensor, tensor]]), 'dist_comm_reduce_scatter_op',
             lambda op: (output, [tensor, tensor], 2, op, 'test_group')),
            ('_reduce_scatter_base', (output, tensor), 'dist_comm_reduce_scatter_tensor_op',
             lambda op: (output, tensor, 2, op, 'test_group')),
        )
        with patch.object(pg, 'no_grad', nullcontext), \
                patch.object(pg, 'allow_inflight_collective_as_graph_input', return_value=False):
            for method, arguments, native, expected_args in cases:
                for value, expected in ((ReduceOp.SUM, 'sum'), (ReduceOp.AVG, 'avg'),
                                        (ReduceOp(ReduceOp.AVG), 'avg')):
                    opts = SimpleNamespace(reduceOp=value, rootRank=0)
                    with self.subTest(method=method, operation=value), patch.object(pg, native) as call:
                        call.return_value = work if method == 'reduce' else (output, work)
                        self.assertIs(getattr(group, method)(*arguments, opts), work)
                        call.assert_called_once_with(*expected_args(expected))
                        self.assertIs(opts.reduceOp, value)
                with self.subTest(method=method, invalid=True), patch.object(pg, native) as call:
                    with self.assertRaises(ValueError):
                        getattr(group, method)(*arguments, SimpleNamespace(reduceOp=ReduceOp.BAND, rootRank=0))
                    call.assert_not_called()

    def test_native_error_propagates(self):
        """
        Feature: Native reduction failure propagation.
        Description: The native scatter call rejects a backend or data type.
        Expectation: The original error propagates without fallback or fabricated work.
        """
        group = pg.ProcessGroup(SimpleNamespace(prefix_='test_group/'), rank=0, size=2)
        with patch.object(pg, 'dist_comm_reduce_scatter_tensor_op', side_effect=RuntimeError('backend failure')):
            with self.assertRaisesRegex(RuntimeError, 'backend failure'):
                group._reduce_scatter_base(object(), object(), SimpleNamespace(reduceOp=ReduceOp.AVG))
