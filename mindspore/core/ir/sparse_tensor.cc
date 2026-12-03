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
#include <iterator>
#include <memory>
#include <string>
#include <vector>
#include "ir/tensor.h"

namespace mindspore::tensor {
void Tensor::RequireStrided(const char *operation) const {
  if (has_sparse_storage()) {
    MS_EXCEPTION(TypeError) << operation << " requires a strided Tensor, but got " << TensorLayoutName(layout())
                            << ". Access its components or explicitly call to_dense().";
  }
}

int64_t Tensor::nnz() const {
  if (!has_sparse_storage()) MS_EXCEPTION(TypeError) << "_nnz requires a sparse Tensor.";
  return sparse_data_->values->shape().front();
}

bool Tensor::is_coalesced() const {
  if (!is_sparse()) MS_EXCEPTION(TypeError) << "is_coalesced requires a sparse COO Tensor.";
  // A writable index alias invalidates any previously established ordering guarantee.
  return sparse_data_->coalesced &&
         sparse_data_->indices_version == sparse_data_->indices->version().storage_mutation_epoch();
}

std::vector<TensorPtr> Tensor::sparse_components() const {
  if (!has_sparse_storage()) return {};
  if (is_sparse_csr()) return {sparse_data_->compressed_indices, sparse_data_->indices, sparse_data_->values};
  return {sparse_data_->indices, sparse_data_->values};
}

std::vector<uint32_t> Tensor::sparse_versions() const {
  std::vector<uint32_t> versions;
  const auto components = sparse_components();
  versions.reserve(components.size());
  std::transform(components.begin(), components.end(), std::back_inserter(versions),
                 [](const auto &component) { return component->version().current_version(); });
  return versions;
}

std::shared_ptr<const SparseTensorMeta> Tensor::sparse_meta() const {
  if (!has_sparse_storage()) return nullptr;
  auto meta = std::make_shared<SparseTensorMeta>();
  meta->layout = layout();
  meta->sparse_dim = sparse_data_->sparse_dim;
  meta->dense_dim = sparse_data_->dense_dim;
  meta->nnz = nnz();
  meta->index_dtype = sparse_data_->indices->data_type();
  meta->coalesced = is_sparse() && is_coalesced();
  for (const auto &component : sparse_components()) meta->component_shapes.push_back(component->shape());
  return meta;
}

void Tensor::SetSparseData(const ShapeVector &shape, const SparseTensorData &data) {
  MS_EXCEPTION_IF_NULL(data.indices);
  MS_EXCEPTION_IF_NULL(data.values);
  if (data.layout != TensorLayout::kSparseCoo && data.layout != TensorLayout::kSparseCsr) {
    MS_EXCEPTION(ValueError) << "Invalid sparse layout.";
  }
  if (data.indices->has_sparse_storage() || data.values->has_sparse_storage() ||
      (data.compressed_indices != nullptr && data.compressed_indices->has_sparse_storage())) {
    MS_EXCEPTION(TypeError) << "Sparse components must be strided Tensors.";
  }
  if (std::any_of(shape.begin(), shape.end(), [](int64_t d) { return d < 0; }) || data.sparse_dim < 0 ||
      data.dense_dim < 0 || data.sparse_dim + data.dense_dim != static_cast<int64_t>(shape.size())) {
    MS_EXCEPTION(ValueError) << "Invalid logical shape or sparse/dense dimensions.";
  }
  const auto &values_shape = data.values->shape();
  const auto &indices_shape = data.indices->shape();
  if (values_shape.size() != static_cast<size_t>(data.dense_dim + 1) ||
      !std::equal(values_shape.begin() + 1, values_shape.end(), shape.begin() + data.sparse_dim)) {
    MS_EXCEPTION(ValueError) << "Sparse values must have shape [nnz, *dense_shape].";
  }
  const auto index_type = data.indices->data_type();
  if (data.layout == TensorLayout::kSparseCoo) {
    if (index_type != kNumberTypeInt64 || indices_shape != ShapeVector{data.sparse_dim, values_shape[0]}) {
      MS_EXCEPTION(ValueError) << "COO indices must be int64 with shape [sparse_dim, nnz].";
    }
  } else {
    MS_EXCEPTION_IF_NULL(data.compressed_indices);
    if (shape.size() != 2) MS_EXCEPTION(ValueError) << "CSR requires a two-dimensional shape.";
    const ShapeVector expected_crow_shape{shape[0] + 1};
    const ShapeVector expected_col_shape{values_shape[0]};
    if (data.sparse_dim != 2 || data.dense_dim != 0 ||
        (index_type != kNumberTypeInt32 && index_type != kNumberTypeInt64) ||
        data.compressed_indices->data_type() != index_type || data.compressed_indices->shape() != expected_crow_shape ||
        indices_shape != expected_col_shape) {
      MS_EXCEPTION(ValueError) << "CSR requires a two-dimensional shape and matching int32/int64 crow/col indices.";
    }
  }
  auto components = std::vector<TensorPtr>{data.indices, data.values};
  if (data.compressed_indices != nullptr) components.push_back(data.compressed_indices);
  const auto &value_address = data.values->device_address();
  MS_EXCEPTION_IF_NULL(value_address);
  for (const auto &component : components) {
    const auto &address = component->device_address();
    MS_EXCEPTION_IF_NULL(address);
    if (address->GetDeviceType() != value_address->GetDeviceType() ||
        address->device_id() != value_address->device_id()) {
      MS_EXCEPTION(ValueError) << "All sparse components must be on the same device.";
    }
  }
  auto payload = std::make_shared<SparseTensorData>(data);
  payload->indices_version = data.indices->version().TrackStorageMutations();
  (void)data.values->version().TrackStorageMutations();
  if (data.compressed_indices != nullptr) (void)data.compressed_indices->version().TrackStorageMutations();
  // Publish only after validation. Old component views retain shared ownership.
  shape_ = shape;
  data_type_ = data.values->data_type();
  sparse_data_ = std::move(payload);
  device_sync_.reset();
  storage_info_.reset();
  implicit_copy_address_.reset();
  implicit_copy_storage_info_.reset();
}
}  // namespace mindspore::tensor
