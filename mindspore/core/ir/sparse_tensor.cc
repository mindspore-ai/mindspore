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

#include <algorithm>
#include <limits>
#include <memory>
#include <utility>
#include "ir/tensor.h"

namespace mindspore::tensor {
namespace {
void CheckShape(const ShapeVector &shape) {
  if (std::any_of(shape.begin(), shape.end(), [](int64_t d) { return d < 0; })) {
    MS_EXCEPTION(ValueError) << "Sparse dimensions must be nonnegative.";
  }
}
void CheckComponent(const TensorPtr &component) {
  MS_EXCEPTION_IF_NULL(component);
  if (component->has_sparse_storage()) MS_EXCEPTION(TypeError) << "Sparse components must be strided Tensors.";
  CheckShape(component->shape());
}
void CheckDevice(const TensorPtr &component, const TensorPtr &values) {
  const auto &address = component->device_address();
  const auto &value_address = values->device_address();
  MS_EXCEPTION_IF_NULL(address);
  MS_EXCEPTION_IF_NULL(value_address);
  if (address->GetDeviceType() != value_address->GetDeviceType() ||
      address->device_id() != value_address->device_id()) {
    MS_EXCEPTION(ValueError) << "All sparse components must be on the same device.";
  }
}
const TensorPtr &GetValidatedSparseValues(const ShapeVector &shape,
                                          const std::shared_ptr<const SparseTensorData> &sparse_data) {
  MS_EXCEPTION_IF_NULL(sparse_data);
  if (sparse_data->layout() == TensorLayout::kSparseCoo) {
    const auto *data = dynamic_cast<const SparseCooTensorData *>(sparse_data.get());
    MS_EXCEPTION_IF_NULL(data);
    data->Validate(shape);
    return data->values();
  }
  if (!IsSparseCompressed(sparse_data->layout())) {
    MS_EXCEPTION(ValueError) << "Invalid sparse Tensor layout.";
  }
  const auto *data = dynamic_cast<const SparseCompressedData *>(sparse_data.get());
  MS_EXCEPTION_IF_NULL(data);
  data->Validate(shape);
  return data->values();
}
}  // namespace

SparseCooTensorData::SparseCooTensorData(TensorPtr indices, TensorPtr values, const ShapeVector &shape, bool coalesced)
    : SparseTensorData(TensorLayout::kSparseCoo),
      indices_(std::move(indices)),
      values_(std::move(values)),
      coalesced_(coalesced) {
  CheckComponent(indices_);
  CheckComponent(values_);
  if (indices_->data_type() != kNumberTypeInt64 || indices_->shape().size() != 2 || values_->shape().empty() ||
      indices_->shape()[1] != values_->shape()[0]) {
    MS_EXCEPTION(ValueError) << "COO requires int64 indices [sparse_dim, nnz] and values [nnz, *dense_shape].";
  }
  Validate(shape);
  indices_epoch_at_coalescing_ = indices_->version().TrackStorageMutations();
  (void)values_->version().TrackStorageMutations();
}
int64_t SparseCooTensorData::sparse_dim() const { return indices_->shape()[0]; }
int64_t SparseCooTensorData::dense_dim() const { return static_cast<int64_t>(values_->shape().size()) - 1; }
int64_t SparseCooTensorData::nnz() const { return values_->shape()[0]; }
bool SparseCooTensorData::is_coalesced() const {
  return coalesced_ && indices_epoch_at_coalescing_ == indices_->version().storage_mutation_epoch();
}
void SparseCooTensorData::Validate(const ShapeVector &shape) const {
  CheckShape(shape);
  if (sparse_dim() > static_cast<int64_t>(shape.size()) ||
      sparse_dim() + dense_dim() != static_cast<int64_t>(shape.size()) ||
      !std::equal(values_->shape().begin() + 1, values_->shape().end(), shape.begin() + sparse_dim())) {
    MS_EXCEPTION(ValueError) << "COO logical shape must match sparse dimensions and trailing dense values dimensions.";
  }
  CheckDevice(indices_, values_);
}

SparseCompressedData::SparseCompressedData(TensorLayout layout, TensorPtr compressed_indices, TensorPtr plain_indices,
                                           TensorPtr values, const ShapeVector &shape)
    : SparseTensorData(layout),
      compressed_indices_(std::move(compressed_indices)),
      plain_indices_(std::move(plain_indices)),
      values_(std::move(values)) {
  if (!IsSparseCompressed(layout)) MS_EXCEPTION(ValueError) << "Invalid compressed sparse layout.";
  CheckComponent(compressed_indices_);
  CheckComponent(plain_indices_);
  CheckComponent(values_);
  const auto index_type = plain_indices_->data_type();
  if ((index_type != kNumberTypeInt32 && index_type != kNumberTypeInt64) ||
      compressed_indices_->data_type() != index_type || compressed_indices_->shape().empty() ||
      plain_indices_->shape().size() != compressed_indices_->shape().size()) {
    MS_EXCEPTION(ValueError) << "Compressed indices require matching int32/int64 types and rank >= 1.";
  }
  if (dense_dim() < 0) MS_EXCEPTION(ValueError) << "Compressed values have too few dimensions.";
  Validate(shape);
  (void)compressed_indices_->version().TrackStorageMutations();
  (void)plain_indices_->version().TrackStorageMutations();
  (void)values_->version().TrackStorageMutations();
}
int64_t SparseCompressedData::batch_dim() const {
  return static_cast<int64_t>(compressed_indices_->shape().size()) - 1;
}
int64_t SparseCompressedData::dense_dim() const {
  return static_cast<int64_t>(values_->shape().size()) - batch_dim() - 1 - (is_block() ? 2 : 0);
}
int64_t SparseCompressedData::nnz() const { return plain_indices_->shape().back(); }
bool SparseCompressedData::is_block() const {
  return layout() == TensorLayout::kSparseBsr || layout() == TensorLayout::kSparseBsc;
}
void SparseCompressedData::Validate(const ShapeVector &shape) const {
  CheckShape(shape);
  const auto batch = static_cast<size_t>(batch_dim());
  const auto &pointers = compressed_indices_->shape();
  const auto &indices = plain_indices_->shape();
  const auto &values = values_->shape();
  if (shape.size() != batch + 2 + static_cast<size_t>(dense_dim()) ||
      !std::equal(shape.begin(), shape.begin() + batch, pointers.begin()) ||
      !std::equal(shape.begin(), shape.begin() + batch, indices.begin()) ||
      !std::equal(shape.begin(), shape.begin() + batch, values.begin()) || values[batch] != nnz() ||
      !std::equal(shape.begin() + batch + 2, shape.end(), values.begin() + batch + 1 + (is_block() ? 2 : 0))) {
    MS_EXCEPTION(ValueError) << "Compressed sparse batch, nnz or dense dimensions do not match logical shape.";
  }
  const bool row_compressed = layout() == TensorLayout::kSparseCsr || layout() == TensorLayout::kSparseBsr;
  auto compressed_size = shape[batch + (row_compressed ? 0 : 1)];
  if (is_block()) {
    const auto block_rows = values[batch + 1];
    const auto block_cols = values[batch + 2];
    if (block_rows <= 0 || block_cols <= 0 || shape[batch] % block_rows != 0 || shape[batch + 1] % block_cols != 0) {
      MS_EXCEPTION(ValueError) << "Block dimensions must be positive and divide the logical matrix dimensions.";
    }
    compressed_size /= row_compressed ? block_rows : block_cols;
  }
  if (compressed_size == std::numeric_limits<int64_t>::max() || pointers.back() != compressed_size + 1) {
    MS_EXCEPTION(ValueError) << "Compressed pointer length must equal the compressed matrix dimension plus one.";
  }
  CheckDevice(compressed_indices_, values_);
  CheckDevice(plain_indices_, values_);
}

void Tensor::InitializeSparseStorage() {
  const auto &values = GetValidatedSparseValues(shape_, sparse_data_);
  auto info = std::make_unique<DeviceInfo>();
  info->device_type_ = values->device_type();
  info->device_id_ = values->device_address()->device_id();
  data_type_ = values->data_type();
  device_info_ = std::move(info);
}

void Tensor::RequireStrided(const char *operation) const {
  if (has_sparse_storage()) {
    MS_EXCEPTION(TypeError) << operation << " requires a strided Tensor, but got " << TensorLayoutName(layout())
                            << ". Access its components or explicitly call to_dense().";
  }
}
int64_t Tensor::nnz() const {
  if (!has_sparse_storage()) MS_EXCEPTION(TypeError) << "_nnz requires a sparse Tensor.";
  if (is_sparse()) return static_cast<const SparseCooTensorData &>(*sparse_data_).nnz();
  return static_cast<const SparseCompressedData &>(*sparse_data_).nnz();
}
bool Tensor::is_coalesced() const {
  if (!is_sparse()) MS_EXCEPTION(TypeError) << "is_coalesced requires a sparse COO Tensor.";
  return static_cast<const SparseCooTensorData &>(*sparse_data_).is_coalesced();
}

void Tensor::SetSparseStorage(ShapeVector shape, std::shared_ptr<const SparseTensorData> sparse_data) {
  if (!has_sparse_storage()) {
    MS_EXCEPTION(TypeError) << "SetSparseStorage requires an existing sparse Tensor.";
  }
  const auto &values = GetValidatedSparseValues(shape, sparse_data);
  if (layout() != sparse_data->layout() || data_type() != values->data_type() ||
      device_type() != values->device_type() ||
      static_cast<uint32_t>(device_info_->device_id_) != values->device_address()->device_id()) {
    MS_EXCEPTION(ValueError) << "Sparse storage replacement requires matching sparse layout, dtype and device.";
  }
  // Validation precedes mutation. Only the explicitly supplied shape and bindings
  // are moved; no Tensor state or component buffer is copied.
  shape_ = std::move(shape);
  sparse_data_ = std::move(sparse_data);
  device_sync_.reset();
  storage_info_.reset();
  implicit_copy_address_.reset();
  implicit_copy_storage_info_.reset();
}
}  // namespace mindspore::tensor
