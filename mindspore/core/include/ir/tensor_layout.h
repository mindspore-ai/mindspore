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

#ifndef MINDSPORE_CORE_IR_TENSOR_LAYOUT_H_
#define MINDSPORE_CORE_IR_TENSOR_LAYOUT_H_

#include <cstdint>
#include <vector>
#include "mindapi/base/type_id.h"
#include "mindapi/base/shape_vector.h"

namespace mindspore::tensor {
// Logical layout is independent of a backend's ND/NZ storage format.
enum class TensorLayout : uint8_t {
  kStrided = 0,
  kSparseCoo = 1,
  kSparseCsr = 2,
  kSparseCsc = 3,
  kSparseBsr = 4,
  kSparseBsc = 5
};

inline bool IsSparseCompressed(TensorLayout layout) {
  return layout == TensorLayout::kSparseCsr || layout == TensorLayout::kSparseCsc ||
         layout == TensorLayout::kSparseBsr || layout == TensorLayout::kSparseBsc;
}

inline const char *TensorLayoutName(TensorLayout layout) {
  switch (layout) {
    case TensorLayout::kStrided:
      return "strided";
    case TensorLayout::kSparseCoo:
      return "sparse_coo";
    case TensorLayout::kSparseCsr:
      return "sparse_csr";
    case TensorLayout::kSparseCsc:
      return "sparse_csc";
    case TensorLayout::kSparseBsr:
      return "sparse_bsr";
    case TensorLayout::kSparseBsc:
      return "sparse_bsc";
    default:
      return "unknown";
  }
}

}  // namespace mindspore::tensor
#endif  // MINDSPORE_CORE_IR_TENSOR_LAYOUT_H_
