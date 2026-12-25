/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "infer/ops_func_impl/inplace_copy.h"
#include <vector>
#include <memory>
#include <string>
#include <utility>
#include "mindspore/ops/ops_utils/op_utils.h"
#include "ir/dtype.h"
#include "utils/check_convert_utils.h"
#include "utils/shape_utils.h"

namespace mindspore::ops {
void CheckInplaceCopyShape(const ShapeVector &dst_shape, const ShapeVector &src_shape) {
  if (!IsBroadcastable(dst_shape, src_shape)) {
    MS_EXCEPTION(RuntimeError) << "For 'InplaceCopy', cannot broadcast source shape (" << ShapeVectorToString(src_shape)
                               << ") to destination shape (" << ShapeVectorToString(dst_shape) << ").";
  }
}

ShapeArray InplaceCopyFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  return {input_infos[kInputIndex0]->GetShape()};
}

std::vector<TypeId> InplaceCopyFuncImpl::InferType(const PrimitivePtr &primitive,
                                                   const InferInfoPtrList &input_infos) const {
  return {input_infos[kInputIndex0]->GetType()};
}
}  // namespace mindspore::ops
