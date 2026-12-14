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
"""Mock RNG routing only; real meta dispatch and data movement are covered by the matching ST file."""

import unittest
from unittest.mock import patch

import mindspore as ms
from mindspore.ops.function import random_func


class TestMetaUniformRouting(unittest.TestCase):
    """Keep metadata inference separate from random sampling."""

    def test_meta_uniform_does_not_step_generator(self):
        """
        Feature: Meta uniform RNG isolation.
        Description: Route a meta input with default and explicit generators while mocking the primitive.
        Expectation: The primitive receives the input, and no generator state is advanced.
        """
        source = ms.Tensor(shape=(2, 3), dtype=ms.float32, device="meta")
        for generator in (None, ms.Generator()):
            with self.subTest(generator=generator):
                with patch.object(ms.Generator, "_step", side_effect=AssertionError("must not sample")):
                    with patch.object(random_func, "inplace_uniform_op", return_value=source) as primitive:
                        result = random_func.uniform_(source, 1, 16, generator=generator)
                self.assertIs(result, source)
                primitive.assert_called_once()
                self.assertIs(primitive.call_args.args[0], source)
                self.assertEqual(primitive.call_args.args[1:3], (1, 16))
                seed, offset = primitive.call_args.args[3:5]
                self.assertIsNot(seed, offset)
                self.assertIsNot(seed, random_func.generator_step_)
                self.assertIsNot(offset, random_func.generator_step_)
                for placeholder in (seed, offset):
                    self.assertEqual(placeholder.shape, ())
                    self.assertEqual(placeholder.dtype, ms.int64)

    def test_meta_uniform_rejects_invalid_generator(self):
        """
        Feature: Meta uniform argument validation.
        Description: Supply a non-generator object to uniform_ on a meta input.
        Expectation: TypeError is raised before invoking the primitive.
        """
        source = ms.Tensor(shape=(2,), dtype=ms.float32, device="meta")
        with patch.object(random_func, "inplace_uniform_op") as primitive:
            with self.assertRaisesRegex(TypeError, "Generator"):
                random_func.uniform_(source, generator=object())
        primitive.assert_not_called()

    def test_real_uniform_keeps_generator_path(self):
        """
        Feature: Real uniform routing.
        Description: Mock sampling and execution for an ordinary host tensor.
        Expectation: The supplied generator advances once and its state is passed unchanged to the primitive.
        """
        source = ms.Tensor([1.0], ms.float32)
        generator = ms.Generator()
        seed, offset = object(), object()
        with patch.object(ms.Generator, "_step", return_value=(seed, offset)) as step:
            with patch.object(random_func, "inplace_uniform_op", return_value=source) as primitive:
                self.assertIs(random_func.uniform_(source, generator=generator), source)
        step.assert_called_once()
        primitive.assert_called_once()
        self.assertIs(primitive.call_args.args[3], seed)
        self.assertIs(primitive.call_args.args[4], offset)
