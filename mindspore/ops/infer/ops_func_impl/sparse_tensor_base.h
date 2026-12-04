/**
 * Copyright 2026 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_OPS_INFER_SPARSE_TENSOR_BASE_H_
#define MINDSPORE_OPS_INFER_SPARSE_TENSOR_BASE_H_
#include <vector>
#include "ops/ops_func_impl/op_func_impl.h"
namespace mindspore::ops {
// Concrete eager outputs are planned and bound by the layout implementation.
// Do not let a graph/legacy inference path silently erase the sparse layout.
class OPS_API SparseTensorBaseFuncImpl : public OpFuncImpl {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &) const override {
    MS_EXCEPTION(TypeError) << primitive->name() << " requires the PyNative Tensor layout execution path.";
  }
  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &) const override {
    MS_EXCEPTION(TypeError) << primitive->name() << " requires the PyNative Tensor layout execution path.";
  }
};
}  // namespace mindspore::ops
#endif  // MINDSPORE_OPS_INFER_SPARSE_TENSOR_BASE_H_
