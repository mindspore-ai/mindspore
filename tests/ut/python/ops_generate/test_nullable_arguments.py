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
"""Operator generation must distinguish nullable arguments from default arguments."""
import sys
import unittest
from pathlib import Path

def load_generation_modules():
    """Resolve generator modules from this checkout without requiring a built wheel."""
    root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(root / 'mindspore/python/mindspore/ops_generate'))
    try:
        from common.op_proto import OpProto as proto_cls
        from api.cpp_create_prim_instance_helper_generator import CppCreatePrimInstanceHelperGenerator as helper_cls
        from op_def.ops_def_cc_generator import process_input_args as input_processor
        from pyboost.op_template_parser import OpTemplateParser as parser_cls
        from pyboost.pyboost_utils import get_input_args_type_str as type_string
        from pyboost.pyboost_utils import is_optional_param as optional_param
        from pyboost.pyboost_utils import get_convert_type_str as parser_conversion
        from pyboost.pyboost_utils import get_value_convert_type_str as value_conversion
        return (proto_cls, helper_cls, input_processor, parser_cls, type_string, optional_param,
                parser_conversion, value_conversion)
    finally:
        sys.path.pop(0)


(OpProto, CppCreatePrimInstanceHelperGenerator, process_input_args,
 OpTemplateParser, get_input_args_type_str, is_optional_param,
 get_convert_type_str, get_value_convert_type_str) = load_generation_modules()


def make_proto(argument):
    """Use the real YAML loader, rather than manually constructing OpArg flags."""
    return OpProto.load_from_yaml('nullable_probe', {
        'args': {'input': {'dtype': 'tensor'}, 'to': argument},
        'returns': {'output': {'dtype': 'tensor'}},
        'function': {'disable': True},
    })


class TestNullableArguments(unittest.TestCase):
    """Exercise signatures, C++ conversions and graph-default metadata together."""

    def test_required_nullable(self):
        """
        Feature: Required-nullable operator argument generation.
        Description: Required nullable values use optional conversions without an omission default.
        Expectation: The argument accepts None and has no omission default.
        """
        proto = make_proto({'dtype': 'int', 'nullable': True})
        signature = OpTemplateParser(proto).generate_signature_str(is_tensor_api=False)
        self.assertEqual(signature, '"NullableProbe(tensor input, int? to)"')
        self.assertEqual(get_input_args_type_str('int', is_optional_param(proto.op_args[1])),
                         'std::optional<Int64ImmPtr>')
        defaults = CppCreatePrimInstanceHelperGenerator().generate_op_arg_default_value([proto])
        self.assertNotIn('"to"', defaults)
        self.assertFalse(proto.op_args[1].as_init_arg)
        _, _, metadata = process_input_args(proto)
        self.assertIn("/*.is_optional_=*/true", metadata)

    def test_nullable_with_non_none_default(self):
        """
        Feature: Required-nullable operator argument generation.
        Description: Nullability and a non-None default remain independent.
        Expectation: Optional conversion and the non-None default are both preserved.
        """
        proto = make_proto({'dtype': 'int', 'nullable': True, 'default': 0})
        signature = OpTemplateParser(proto).generate_signature_str(is_tensor_api=False)
        self.assertEqual(signature, '"NullableProbe(tensor input, int? to=0)"')
        defaults = CppCreatePrimInstanceHelperGenerator().generate_op_arg_default_value([proto])
        self.assertIn('"to": 0', defaults)
        self.assertTrue(is_optional_param(proto.op_args[1]))

    def test_legacy_none_default(self):
        """
        Feature: Required-nullable operator argument generation.
        Description: Existing None defaults keep their original signatures and graph defaults.
        Expectation: The existing signature and None default remain unchanged.
        """
        proto = make_proto({'dtype': 'int', 'default': 'None'})
        signature = OpTemplateParser(proto).generate_signature_str(is_tensor_api=False)
        self.assertEqual(signature, '"NullableProbe(tensor input, int to=None)"')
        defaults = CppCreatePrimInstanceHelperGenerator().generate_op_arg_default_value([proto])
        self.assertIn('"to": None', defaults)
        self.assertTrue(is_optional_param(proto.op_args[1]))

    def test_required_nonnullable(self):
        """
        Feature: Required-nullable operator argument generation.
        Description: A required integer remains nonnullable when no flag is supplied.
        Expectation: The argument remains required and uses a non-optional conversion.
        """
        proto = make_proto({'dtype': 'int'})
        signature = OpTemplateParser(proto).generate_signature_str(is_tensor_api=False)
        self.assertEqual(signature, '"NullableProbe(tensor input, int to)"')
        self.assertFalse(is_optional_param(proto.op_args[1]))
        self.assertEqual(get_input_args_type_str('int', is_optional_param(proto.op_args[1])), 'Int64ImmPtr')

    def test_supported_nullable_types(self):
        """
        Feature: Required-nullable operator argument generation.
        Description: Existing optional conversions also serve required nullable values.
        Expectation: Each supported dtype uses an optional C++ conversion.
        """
        for dtype in ('bool', 'int', 'float', 'number', 'tensor', 'str', 'tuple[int]'):
            with self.subTest(dtype=dtype):
                proto = make_proto({'dtype': dtype, 'nullable': True})
                result = get_input_args_type_str(dtype, is_optional_param(proto.op_args[1]))
                self.assertTrue(result.startswith('std::optional<'))
                self.assertFalse(proto.op_args[1].as_init_arg)

    def test_nullable_bool_with_false_default(self):
        """
        Feature: Required-nullable operator argument generation.
        Description: A nullable bool keeps False as its omission default throughout generation.
        Expectation: False stays the default and None uses the optional bool conversion.
        """
        proto = make_proto({'dtype': 'bool', 'nullable': True, 'default': False})
        signature = OpTemplateParser(proto).generate_signature_str(is_tensor_api=False)
        self.assertEqual(signature, '"NullableProbe(tensor input, bool? to=False)"')
        self.assertEqual(get_input_args_type_str('bool', is_optional_param(proto.op_args[1])),
                         'std::optional<BoolImmPtr>')
        self.assertEqual(get_input_args_type_str('bool', False), 'BoolImmPtr')
        self.assertEqual(get_convert_type_str('bool', True), 'ToBoolOptional')
        self.assertEqual(get_value_convert_type_str('bool', True), 'ToBoolOptional')
        self.assertEqual(get_convert_type_str('bool', False), 'ToBool')
        self.assertEqual(get_value_convert_type_str('bool', False), 'ToBool')
        defaults = CppCreatePrimInstanceHelperGenerator().generate_op_arg_default_value([proto])
        self.assertIn('"to": False', defaults)
        _, _, metadata = process_input_args(proto)
        self.assertIn("/*.is_optional_=*/true", metadata)

    def test_nullable_requires_boolean(self):
        """
        Feature: Required-nullable operator argument generation.
        Description: Reject a string flag rather than treating it as truthy.
        Expectation: A non-boolean nullable flag raises TypeError.
        """
        with self.assertRaises(TypeError):
            make_proto({'dtype': 'int', 'nullable': 'true'})


if __name__ == '__main__':
    unittest.main()
