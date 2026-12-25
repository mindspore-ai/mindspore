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
        Description: Route a meta input with default and explicit generators while mocking the generated binding.
        Expectation: Python forwards the generator without reserving a seed or offset.
        """
        source = ms.Tensor(shape=(2, 3), dtype=ms.float32, device="meta")
        for generator in (None, ms.Generator()):
            with self.subTest(generator=generator):
                with patch.object(ms.Generator, "_step", side_effect=AssertionError("must not sample")):
                    with patch.object(random_func, "_uniform__instance", return_value=source) as primitive:
                        result = random_func.uniform_(source, 1, 16, generator=generator)
                self.assertIs(result, source)
                primitive.assert_called_once_with(source, 1, 16, generator=generator)

    def test_meta_uniform_rejects_invalid_generator(self):
        """
        Feature: Meta uniform argument validation.
        Description: Supply a non-generator object to uniform_ on a meta input.
        Expectation: TypeError is raised before invoking the primitive.
        """
        source = ms.Tensor(shape=(2,), dtype=ms.float32, device="meta")
        with patch.object(random_func, "_uniform__instance") as primitive:
            with self.assertRaisesRegex(TypeError, "Generator"):
                random_func.uniform_(source, generator=object())
        primitive.assert_not_called()

    def test_real_uniform_keeps_generator_path(self):
        """
        Feature: Real uniform routing.
        Description: Mock the generated binding for an ordinary host tensor.
        Expectation: Only the backend may advance the generator at execution time.
        """
        source = ms.Tensor([1.0], ms.float32)
        generator = ms.Generator()
        with patch.object(ms.Generator, "_step", side_effect=AssertionError("must not sample")):
            with patch.object(random_func, "_uniform__instance", return_value=source) as primitive:
                self.assertIs(random_func.uniform_(source, generator=generator), source)
        primitive.assert_called_once_with(source, generator=generator)

    def test_meta_randperm_skips_sampling(self):
        """
        Feature: Meta randperm RNG isolation.
        Description: Request metadata with both default and explicit dtypes.
        Expectation: The result has the requested metadata and no sampling kernel runs.
        """
        generator = ms.Generator()
        with patch.object(random_func, "_randperm_instance") as sample:
            for dtype in (None, ms.int32):
                result = random_func.randperm_ext(5, generator=generator, dtype=dtype, device="meta")
                self.assertTrue(result.is_meta)
                self.assertEqual(result.shape, (5,))
                self.assertEqual(result.dtype, ms.int64 if dtype is None else dtype)
        sample.assert_not_called()

    def test_real_randperm_forwards_options(self):
        """
        Feature: Randperm factory argument forwarding.
        Description: Supply the size by keyword with a generator and nullable pin_memory.
        Expectation: The generated binding receives the original options.
        """
        generator = ms.Generator()
        with patch.object(random_func, "_randperm_instance") as sample:
            result = random_func.randperm_ext(n=5, generator=generator, dtype=ms.int32, pin_memory=None)
        self.assertIs(result, sample.return_value)
        sample.assert_called_once_with(5, generator=generator, dtype=ms.int32, device=None, pin_memory=None)
