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

#ifndef MINDSPORE_OPS_INFER_OPS_FUNC_IMPL_INPLACE_MATMUL_H_
#define MINDSPORE_OPS_INFER_OPS_FUNC_IMPL_INPLACE_MATMUL_H_

#include "infer/ops_func_impl/inplace_addmm.h"

namespace mindspore {
namespace ops {
// Both operators preserve the shape and dtype of their first (writable) argument.
class OPS_API InplaceMatmulFuncImpl : public InplaceAddmmFuncImpl {};
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_OPS_INFER_OPS_FUNC_IMPL_INPLACE_MATMUL_H_
