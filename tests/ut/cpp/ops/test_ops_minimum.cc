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
#include <vector>
#include <memory>
#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "ir/tensor.h"
#include "infer/ops_func_impl/minimum.h"
#include "ops/test_ops.h"
#include "ops_utils/op_utils.h"

namespace mindspore {
namespace ops {
class TestMinimum : public TestOps, public testing::WithParamInterface<BroadcastOpParams> {};

TEST_P(TestMinimum, minimum_dyn_shape) {
  auto primitive = std::make_shared<Primitive>("Minimum");
  ASSERT_NE(primitive, nullptr);
  const auto &param = GetParam();
  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  auto y = std::make_shared<abstract::AbstractTensor>(param.y_type, param.y_shape);
  ASSERT_NE(x, nullptr);
  ASSERT_NE(y, nullptr);
  std::vector<abstract::AbstractBasePtr> input_args{std::move(x), std::move(y)};
  auto infer_impl = std::make_shared<MinimumFuncImpl>();
  ASSERT_NE(infer_impl, nullptr);
  auto infer_shape = infer_impl->InferShape(primitive, input_args);
  ASSERT_NE(infer_shape, nullptr);
  auto infer_type = infer_impl->InferType(primitive, input_args);
  ASSERT_NE(infer_type, nullptr);

  auto expect_shape = std::make_shared<abstract::Shape>(param.out_shape);
  ASSERT_NE(expect_shape, nullptr);
  auto expect_type = std::make_shared<TensorType>(param.out_type);
  ASSERT_NE(expect_type, nullptr);
  ASSERT_TRUE(*infer_shape == *expect_shape);
  ASSERT_TRUE(*infer_type == *expect_type);
}

INSTANTIATE_TEST_CASE_P(
  TestMinimumGroup, TestMinimum,
  testing::Values(BroadcastOpParams{{1, 3}, kFloat32, {2, 1}, kFloat32, {2, 3}, kFloat32},
                  BroadcastOpParams{{-1, 3}, kFloat32, {-1, 1}, kFloat32, {-1, 3}, kFloat32},
                  BroadcastOpParams{{-1, 1, 3}, kFloat32, {1, -1, 3}, kFloat32, {-1, -1, 3}, kFloat32},
                  BroadcastOpParams{{-1, 2, 3}, kFloat32, {2, -1, 3}, kFloat32, {2, 2, 3}, kFloat32},
                  BroadcastOpParams{{-2}, kFloat32, {2, 3}, kFloat32, {-2}, kFloat32}));

/// Feature: Minimum operator.
/// Description: Call InferShape with zero or one input tensor.
/// Expectation: Throw an exception instead of accessing the missing input.
TEST_F(TestMinimum, infer_shape_rejects_missing_input) {
  const auto primitive = std::make_shared<Primitive>("Minimum");
  const auto input = std::make_shared<abstract::AbstractTensor>(kFloat32, ShapeVector{2, 2});
  const MinimumFuncImpl infer_impl;
  EXPECT_THROW(infer_impl.InferShape(primitive, {}), std::exception);
  EXPECT_THROW(infer_impl.InferShape(primitive, {input}), std::exception);
}

/// Feature: BroadCastInferShape ValuePtrList overload.
/// Description: Pass empty, one-element and null-pointer input lists.
/// Expectation: Throw an exception for each invalid input list.
TEST(TestBroadcastShape, rejects_missing_and_null_value_inputs) {
  const auto input = std::make_shared<tensor::Tensor>(kNumberTypeFloat32, ShapeVector{2, 2});
  EXPECT_THROW(BroadCastInferShape("LogicalAnd", ValuePtrList{}), std::exception);
  EXPECT_THROW(BroadCastInferShape("LogicalAnd", ValuePtrList{input}), std::exception);
  EXPECT_THROW(BroadCastInferShape("LogicalAnd", ValuePtrList{input, nullptr}), std::exception);
}

/// Feature: BroadCastInferShape ValuePtrList overload.
/// Description: Pass two tensors plus an extra gradient tensor.
/// Expectation: Return the broadcast shape of the first two tensors.
TEST(TestBroadcastShape, accepts_additional_arguments) {
  const auto x = std::make_shared<tensor::Tensor>(kNumberTypeFloat32, ShapeVector{2, 1});
  const auto y = std::make_shared<tensor::Tensor>(kNumberTypeBool, ShapeVector{1, 3});
  const auto dout = std::make_shared<tensor::Tensor>(kNumberTypeFloat32, ShapeVector{6});
  EXPECT_EQ(BroadCastInferShape("MaskedSelectGrad", ValuePtrList{x, y, dout}), (ShapeVector{2, 3}));
}
}  // namespace ops
}  // namespace mindspore
