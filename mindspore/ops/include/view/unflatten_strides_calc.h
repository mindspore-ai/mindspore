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

#ifndef MINDSPORE_OPS_INCLUDE_VIEW_UNFLATTEN_STRIDES_CALC_H_
#define MINDSPORE_OPS_INCLUDE_VIEW_UNFLATTEN_STRIDES_CALC_H_

#include <vector>
#include "view/view_strides_calculator.h"

namespace mindspore::ops {
OPS_API TensorStorageInfoPtrList UnflattenBasicTypeCalc(const tensor::TensorPtr &input, const int64_t &dim,
                                                        const std::vector<int64_t> &sizes);
}  // namespace mindspore::ops
#endif  // MINDSPORE_OPS_INCLUDE_VIEW_UNFLATTEN_STRIDES_CALC_H_
