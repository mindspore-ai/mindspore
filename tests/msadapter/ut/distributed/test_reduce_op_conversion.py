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

import importlib
import unittest
from contextlib import nullcontext
from enum import IntEnum
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mindspore import msadapter  # Establish the in-tree compatibility package aliases.
from msadapter._C._distributed_c10d import ProcessGroupGloo
from msadapter.distributed.c10d import process_group as pg
from msadapter.distributed.distributed_c10d import supports_complex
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

    def test_red_op_type_members_match_pytorch(self):
        """
        Feature: PyTorch-compatible ReduceOp.RedOpType members.
        Description: Check public enum names and numeric values against PyTorch c10d.
        Expectation: All exposed members match PyTorch and existing Adapter constants stay unchanged.
        """
        expected_members = {
            'SUM': 0,
            'AVG': 1,
            'PRODUCT': 2,
            'MIN': 3,
            'MAX': 4,
            'BAND': 5,
            'BOR': 6,
            'BXOR': 7,
            'PREMUL_SUM': 8,
        }
        self.assertEqual({name: int(value) for name, value in ReduceOp.RedOpType.__members__.items()},
                         expected_members)
        self.assertFalse(hasattr(ReduceOp.RedOpType, 'UNUSED'))
        self.assertEqual(ReduceOp.SUM, 'sum')
        self.assertEqual(ReduceOp.AVG, 1)
        self.assertEqual(ReduceOp.PRODUCT, 'prod')

    def test_red_op_type_values_and_wrappers(self):
        """
        Feature: RedOpType use in Adapter process-group reductions.
        Description: Convert supported enum values directly and through ReduceOp wrappers.
        Expectation: Native reduction names match existing Adapter behavior.
        """
        supported_ops = (
            (ReduceOp.RedOpType.SUM, 'sum'),
            (ReduceOp.RedOpType.AVG, 'avg'),
            (ReduceOp.RedOpType.PRODUCT, 'prod'),
            (ReduceOp.RedOpType.MIN, 'min'),
            (ReduceOp.RedOpType.MAX, 'max'),
        )
        for operation, expected in supported_ops:
            for value in (operation, ReduceOp(operation)):
                with self.subTest(operation=value):
                    self.assertEqual(pg._reduce_op_to_native(value), expected)

    def test_supports_complex_with_red_op_type(self):
        """
        Feature: Complex reduction validation with RedOpType.
        Description: Check direct and wrapped enum values against PyTorch's complex restrictions.
        Expectation: MAX, MIN, PRODUCT and bitwise operations reject complex tensors.
        """
        unsupported_ops = (ReduceOp.RedOpType.PRODUCT, ReduceOp.RedOpType.MIN,
                           ReduceOp.RedOpType.MAX, ReduceOp.RedOpType.BAND,
                           ReduceOp.RedOpType.BOR, ReduceOp.RedOpType.BXOR)
        for operation in unsupported_ops:
            for value in (operation, ReduceOp(operation)):
                with self.subTest(operation=value):
                    self.assertFalse(supports_complex(value))

        for operation in (ReduceOp.RedOpType.SUM, ReduceOp.RedOpType.AVG):
            for value in (operation, ReduceOp(operation)):
                with self.subTest(operation=value):
                    self.assertTrue(supports_complex(value))

    def test_gloo_store_allreduce_with_red_op_type(self):
        """
        Feature: Gloo store allreduce with RedOpType.
        Description: Execute the store fallback with each reduction accepted by that path.
        Expectation: Direct enums and wrappers choose the same reduction implementation.
        """
        class FakeStore:
            """Provide the store operations used by the single-rank fallback."""

            def __init__(self):
                self.values = {}

            def set(self, key, value):
                self.values[key] = value

            def get(self, key):
                return self.values[key]

            def delete_key(self, key):
                self.values.pop(key, None)

        class FakeTensor:
            """Capture the result copied into the allreduce input."""

            def copy_(self, value):
                self.result = value

        class FakeStacked:
            """Expose simple outcomes for each supported reduction operation."""

            dtype = object()

            def is_floating_point(self):
                return True

            def is_complex(self):
                return False

            def sum(self, dim):
                return ('sum', dim)

            def mean(self, dim):
                return ('avg', dim)

            def max(self, dim):
                return SimpleNamespace(values=('max', dim))

            def min(self, dim):
                return (('min', dim), None)

            def prod(self, dim):
                return ('prod', dim)

        cases = (
            (ReduceOp.RedOpType.SUM, ReduceOp.SUM, ('sum', 0)),
            (ReduceOp.RedOpType.AVG, ReduceOp.AVG, ('avg', 0)),
            (ReduceOp.RedOpType.MAX, ReduceOp.MAX, ('max', 0)),
            (ReduceOp.RedOpType.MIN, ReduceOp.MIN, ('min', 0)),
            (ReduceOp.RedOpType.PRODUCT, ReduceOp.PRODUCT, ('prod', 0)),
        )
        for operation, legacy_value, result in cases:
            for value in (operation, ReduceOp(operation), legacy_value, ReduceOp(legacy_value)):
                with self.subTest(operation=value):
                    tensor = FakeTensor()
                    group = ProcessGroupGloo(FakeStore(), rank=0, size=1, timeout=None)
                    with patch('msadapter._C._distributed_c10d.msadapter.stack', return_value=FakeStacked()), \
                            patch('msadapter._C._distributed_c10d.pickle.dumps', return_value=b'tensor'), \
                            patch('msadapter._C._distributed_c10d.pickle.loads', return_value=tensor):
                        group._allreduce_use_store([tensor], SimpleNamespace(reduceOp=value))
                    self.assertEqual(tensor.result, result)

        class IntegerStacked(FakeStacked):
            """Represent the integer input rejected by PyTorch Gloo AVG."""

            def is_floating_point(self):
                return False

        tensor = FakeTensor()
        group = ProcessGroupGloo(FakeStore(), rank=0, size=1, timeout=None)
        with patch('msadapter._C._distributed_c10d.msadapter.stack', return_value=IntegerStacked()), \
                patch('msadapter._C._distributed_c10d.pickle.dumps', return_value=b'tensor'), \
                patch('msadapter._C._distributed_c10d.pickle.loads', return_value=tensor):
            with self.assertRaisesRegex(RuntimeError, 'requires floating-point or complex tensors'):
                group._allreduce_use_store(
                    [tensor], SimpleNamespace(reduceOp=ReduceOp.RedOpType.AVG))

    def test_red_op_type_unsupported_members(self):
        """
        Feature: Unsupported RedOpType handling.
        Description: Reject bitwise and premultiplied reductions at the native boundary.
        Expectation: Unsupported operations raise ValueError instead of being remapped.
        """
        unsupported_ops = (ReduceOp.RedOpType.BAND, ReduceOp.RedOpType.BOR,
                           ReduceOp.RedOpType.BXOR, ReduceOp.RedOpType.PREMUL_SUM)
        for operation in unsupported_ops:
            with self.subTest(operation=operation), self.assertRaises(ValueError):
                pg._reduce_op_to_native(operation)
            if operation is not ReduceOp.RedOpType.PREMUL_SUM:
                with self.subTest(wrapped_operation=operation), self.assertRaises(ValueError):
                    pg._reduce_op_to_native(ReduceOp(operation))

    def test_red_op_type_boundaries(self):
        """
        Feature: Reduction enum boundary validation.
        Description: Check negative, reserved, out-of-range and large integer values.
        Expectation: Unknown values fail and PREMUL_SUM requires its dedicated constructor.
        """
        invalid_values = (-1, 0, 2, 8, 9, 10, 2**31 - 1)
        for value in invalid_values:
            with self.subTest(value=value), self.assertRaises(ValueError):
                pg._reduce_op_to_native(value)
            if value != ReduceOp.PREMUL_SUM:
                with self.subTest(wrapped_value=value), self.assertRaises(ValueError):
                    pg._reduce_op_to_native(ReduceOp(value))
        for value in (-1, 9, 10, 2**31 - 1):
            with self.subTest(enum_value=value), self.assertRaises(ValueError):
                ReduceOp.RedOpType(value)
        with self.assertRaises(ValueError):
            ReduceOp(ReduceOp.RedOpType.PREMUL_SUM)

    def test_red_op_type_composable_fsdp_import(self):
        """
        Feature: Composable FSDP reduction annotation import.
        Description: Import the module that references ReduceOp.RedOpType in its annotations.
        Expectation: Annotation evaluation does not fail on the missing nested enum.
        """
        importlib.import_module('msadapter.distributed._composable.fsdp._fsdp_collectives')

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
