/**
 * Copyright 2023 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <exception>
#include <memory>
#include "common/common_test.h"
#include "infer/ops_func_impl/maximum.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"

namespace mindspore {
namespace ops {
OP_FUNC_IMPL_TEST_DECLARE(Maximum, MultiInputOpParams);

OP_FUNC_IMPL_TEST_CASES(
  Maximum, testing::Values(MultiInputOpParams{{{9}, {}}, {kFloat32, kFloat32}, {{9}}, {kFloat32}},
                           MultiInputOpParams{{{2, 3}, {3}}, {kFloat32, kFloat32}, {{2, 3}}, {kFloat32}},
                           MultiInputOpParams{{{2, 3}, {2, 1}}, {kFloat32, kFloat32}, {{2, 3}}, {kFloat32}},
                           MultiInputOpParams{{{2, -1}, {2, 1}}, {kFloat32, kFloat32}, {{2, -1}}, {kFloat32}},
                           MultiInputOpParams{{{2, 3}, {2, -1}}, {kFloat32, kFloat32}, {{2, 3}}, {kFloat32}},
                           MultiInputOpParams{{{2, -1}, {2, -1}}, {kFloat32, kFloat32}, {{2, -1}}, {kFloat32}},
                           MultiInputOpParams{{{2, 3}, {-1, 1}}, {kFloat32, kFloat32}, {{2, 3}}, {kFloat32}},
                           MultiInputOpParams{{{-1, 3}, {2, 1}}, {kFloat32, kFloat32}, {{2, 3}}, {kFloat32}},
                           MultiInputOpParams{{{2, 3}, {-2}}, {kFloat32, kFloat32}, {{-2}}, {kFloat32}},
                           MultiInputOpParams{{{-2}, {2, 1}}, {kFloat32, kFloat32}, {{-2}}, {kFloat32}},
                           MultiInputOpParams{{{-2}, {-2}}, {kFloat32, kFloat32}, {{-2}}, {kFloat32}}));

/// Feature: Maximum operator.
/// Description: Call InferShape with only one input tensor.
/// Expectation: Throw an exception instead of accessing the missing input.
TEST_F(TestMaximum, infer_shape_rejects_missing_input) {
  const auto primitive = std::make_shared<Primitive>("Maximum");
  const auto input = std::make_shared<abstract::AbstractTensor>(kFloat32, ShapeVector{2, 2});
  const MaximumFuncImpl infer_impl;
  EXPECT_THROW(infer_impl.InferShape(primitive, {input}), std::exception);
}
}  // namespace ops
}  // namespace mindspore
