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
enum class TensorLayout : uint8_t { kStrided = 0, kSparseCoo = 1, kSparseCsr = 2 };

inline const char *TensorLayoutName(TensorLayout layout) {
  switch (layout) {
    case TensorLayout::kStrided:
      return "strided";
    case TensorLayout::kSparseCoo:
      return "sparse_coo";
    case TensorLayout::kSparseCsr:
      return "sparse_csr";
    default:
      return "unknown";
  }
}

// Value-free metadata describing sparse structure without retaining component buffers.
struct SparseTensorMeta {
  TensorLayout layout{TensorLayout::kSparseCoo};
  int64_t sparse_dim{0};
  int64_t dense_dim{0};
  int64_t nnz{0};
  TypeId index_dtype{kNumberTypeInt64};
  bool coalesced{false};
  std::vector<ShapeVector> component_shapes;

  bool operator==(const SparseTensorMeta &other) const {
    return layout == other.layout && sparse_dim == other.sparse_dim && dense_dim == other.dense_dim &&
           nnz == other.nnz && index_dtype == other.index_dtype && coalesced == other.coalesced &&
           component_shapes == other.component_shapes;
  }
};
}  // namespace mindspore::tensor
#endif  // MINDSPORE_CORE_IR_TENSOR_LAYOUT_H_
