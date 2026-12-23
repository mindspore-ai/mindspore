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

#include "view/unflatten_strides_calc.h"
#include "infer/ops_func_impl/unflatten.h"
#include "view/view_strides_calc.h"

namespace mindspore::ops {
TensorStorageInfoPtrList UnflattenBasicTypeCalc(const tensor::TensorPtr &input, const int64_t &dim,
                                                const std::vector<int64_t> &sizes) {
  MS_EXCEPTION_IF_NULL(input);
  auto shape = UnflattenShape(input->shape(), dim, sizes);
  return ViewStridesCalc(input->shape(), input->stride(), input->storage_info(), shape);
}
}  // namespace mindspore::ops
