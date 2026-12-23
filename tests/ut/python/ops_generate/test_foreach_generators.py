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
"""Regression checks for TensorList inplace and ScalarList generation, without importing MindSpore."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'mindspore/python/mindspore/ops_generate'))

from common.op_proto import OpProto
from pyboost.op_template_parser import OpTemplateParser
from pyboost.auto_grad_impl_cc_generator import AutoGradImplGenerator
from pyboost.pyboost_op_cpp_code_generator import (
    PyboostOpCppGenerator, _generate_inplace_process_cpp_code, _generate_meta_inplace_process,
)
from pyboost.pyboost_overload_functions_cpp_generator import PyboostOverloadFunctionsGenerator
from pyboost.pyboost_utils import get_convert_type_str, get_input_args_type_str, get_input_dtype


def inplace_proto(dtype):
    return OpProto.load_from_yaml('test_inplace', {
        'args': {'input': {'dtype': dtype}, 'other': {'dtype': dtype}},
        'args_signature': {'rw_write': 'input'},
        'returns': {'output': {'dtype': dtype, 'inplace': 'input'}},
        'dispatch': {'enable': True, 'Ascend': 'TestInplaceAscend'},
        'function': {'disable': True}})


class TestForeachGenerators(unittest.TestCase, PyboostOpCppGenerator,
                            PyboostOverloadFunctionsGenerator, AutoGradImplGenerator):
    """Exercise generator internals through their normal subclass access rules."""

    def setUp(self):
        PyboostOpCppGenerator.__init__(self, 'ascend')
        PyboostOverloadFunctionsGenerator.__init__(self)
        AutoGradImplGenerator.__init__(self)

    def test_numeric_sequence_full_type_chain(self):
        """
        Feature: ScalarList generation.
        Description: Resolve required and optional list/tuple numeric input types.
        Expectation: Both Python conversion and native declarations support numeric sequences.
        """
        for container in ('tuple', 'list'):
            dtype = container + '[number]'
            self.assertIn('ToScalarList<', get_convert_type_str(dtype, False))
            self.assertIn('ToScalarListOptional<', get_convert_type_str(dtype, True))
            self.assertEqual(get_input_args_type_str(dtype, False), 'ValueTuplePtr')
            self.assertEqual(get_input_dtype(dtype, False), 'mindspore::ValueTuplePtr')
            self.assertEqual(get_input_dtype(dtype, True), 'std::optional<mindspore::ValueTuplePtr>')

    def test_inplace_tensor_list_uses_declared_argument(self):
        """
        Feature: TensorList inplace generation.
        Description: Generate overlap checks and output aliases for a sequence argument.
        Expectation: Every reference uses the declared list and each output gets its input storage.
        """
        proto = inplace_proto('tuple[tensor]')
        args = OpTemplateParser(proto).parse_call_args_with_types()
        self.assertIn('input_tensor_list', args[0])
        self.assertEqual(self._generate_inplace_check_func(proto),
                         'ThrowExpectionWhenInternalOverlap(input_tensor_list);')
        update = _generate_inplace_process_cpp_code(proto)
        self.assertIn('input_tensor_list->value()', update)
        self.assertIn('outputs_[i]->set_storage_info', update)
        self.assertNotIn('input_tensor->', update)

    def test_meta_inplace_tensor_list(self):
        """
        Feature: Meta TensorList inplace generation.
        Description: Generate output aliases for tuple and list targets with a non-default name.
        Expectation: The entire output vector reuses the tensors from the declared input.
        """
        for dtype in ('tuple[tensor]', 'list[tensor]'):
            proto = inplace_proto(dtype)
            self.assertIn('input_tensor_list', OpTemplateParser(proto).parse_call_args_with_types()[0])
            self.assertEqual(_generate_meta_inplace_process(proto),
                             'outputs_ = ConvertValueTupleToVector<tensor::TensorPtr>(input_tensor_list);')

    def test_tensor_list_public_alias_uses_parsed_original(self):
        """
        Feature: TensorList public return alias.
        Description: Generate the callable body for an inplace TensorList interface.
        Expectation: Execution precedes returning the original parsed Python container.
        """
        proto = SimpleNamespace(op_proto=inplace_proto('tuple[tensor]'), func_name='test_inplace',
                                ascend='pyboost')
        generated = self._get_single_device_dispatcher_str(proto, 'ascend')
        self.assertIn('pyboost_call()', generated)
        self.assertIn('parse_args.arg_list_[0]', generated)

    def test_existing_tensor_inplace_path(self):
        """
        Feature: Existing Tensor inplace generation.
        Description: Generate the ordinary single Tensor overlap and alias path.
        Expectation: Existing Tensor argument names and storage propagation are retained.
        """
        proto = inplace_proto('tensor')
        self.assertEqual(self._generate_inplace_check_func(proto),
                         'ThrowExpectionWhenInternalOverlap(input_tensor);')
        self.assertIn('input_tensor->device_address()', _generate_inplace_process_cpp_code(proto))
        self.assertEqual(_generate_meta_inplace_process(proto), 'outputs_[0] = input_tensor;')

    def test_only_tensor_list_updates_all_versions(self):
        """
        Feature: TensorList version updates.
        Description: Generate no-grad paths for Tensor and TensorList inplace outputs.
        Expectation: Lists select all-element updates while existing Tensor generation is unchanged.
        """
        tensor = self._get_single_do_grad_op(inplace_proto('tensor'))
        sequence = self._get_single_do_grad_op(inplace_proto('tuple[tensor]'))
        self.assertIn('BumpVersionAsync(outputs)', tensor)
        self.assertIn('BumpTensorListVersionAsync(outputs)', sequence)


if __name__ == '__main__':
    unittest.main()
