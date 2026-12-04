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

#ifndef MINDSPORE_CORE_IR_SPARSE_TENSOR_DATA_H_
#define MINDSPORE_CORE_IR_SPARSE_TENSOR_DATA_H_

#include <memory>
#include "ir/meta_tensor.h"
#include "ir/tensor_layout.h"

namespace mindspore::tensor {
class Tensor;
using TensorPtr = std::shared_ptr<Tensor>;

// Storage descriptors own immutable component bindings. Components may share
// buffers with dense views; numerical operations belong to layout kernels.
class MS_CORE_API SparseTensorData {
 public:
  virtual ~SparseTensorData() = default;
  TensorLayout layout() const { return layout_; }

 protected:
  explicit SparseTensorData(TensorLayout layout) : layout_(layout) {}

 private:
  const TensorLayout layout_;
};

class MS_CORE_API SparseCooTensorData final : public SparseTensorData {
 public:
  SparseCooTensorData(TensorPtr indices, TensorPtr values, const ShapeVector &shape, bool coalesced = false);
  const TensorPtr &indices() const { return indices_; }
  const TensorPtr &values() const { return values_; }
  int64_t sparse_dim() const;
  int64_t dense_dim() const;
  int64_t nnz() const;
  bool is_coalesced() const;
  void Validate(const ShapeVector &shape) const;

 private:
  const TensorPtr indices_;
  const TensorPtr values_;
  const bool coalesced_;
  uint64_t indices_epoch_at_coalescing_{0};
};

// CSR/CSC and their block variants share compressed/plain indices. Dimensions
// are derived from component shapes, not stored as duplicate Tensor metadata.
class MS_CORE_API SparseCompressedData final : public SparseTensorData {
 public:
  SparseCompressedData(TensorLayout layout, TensorPtr compressed_indices, TensorPtr plain_indices, TensorPtr values,
                       const ShapeVector &shape);
  const TensorPtr &compressed_indices() const { return compressed_indices_; }
  const TensorPtr &plain_indices() const { return plain_indices_; }
  const TensorPtr &values() const { return values_; }
  int64_t batch_dim() const;
  int64_t dense_dim() const;
  int64_t nnz() const;
  bool is_block() const;
  void Validate(const ShapeVector &shape) const;

 private:
  const TensorPtr compressed_indices_;
  const TensorPtr plain_indices_;
  const TensorPtr values_;
};

}  // namespace mindspore::tensor
#endif  // MINDSPORE_CORE_IR_SPARSE_TENSOR_DATA_H_
