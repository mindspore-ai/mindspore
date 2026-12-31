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
#include <memory>
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "include/utils/tensor_py.h"
#include "ir/tensor_storage_info.h"
#include "utils/shape_utils.h"

namespace {
using mindspore::Format;
using mindspore::ShapeVector;

// Attach producer metadata to an existing device buffer. The fixture never
// converts its contents and never changes the tensor owning the buffer.
py::object DescribeStorage(const py::handle &buffer, const ShapeVector &logical, bool nz, bool dense_alias) {
  const auto raw = mindspore::tensor::ConvertToTensor(buffer);
  if (!raw) {
    throw py::type_error("Expected a tensor.");
  }
  const auto &address = raw->device_address();
  if (!address || address->GetDeviceType() != mindspore::device::DeviceType::kAscend || !raw->is_contiguous() ||
      raw->storage_offset() != 0 || mindspore::NBytesOf(raw->data_type(), logical) > address->GetSize()) {
    throw py::value_error("Expected contiguous Ascend storage large enough for the logical tensor.");
  }
  auto tensor = std::make_shared<mindspore::tensor::Tensor>(raw->data_type(), logical, address);
  tensor->set_format(nz ? Format::FRACTAL_NZ : Format::NHWC);
  if (nz || dense_alias) {
    const auto strides = tensor->stride();
    auto info = std::make_shared<mindspore::TensorStorageInfo>(logical, strides, raw->shape(), strides, true);
    info->is_dense_format_alias = dense_alias;
    tensor->set_storage_info(info);
  }
  return mindspore::tensor::PackTensorToPyObject(tensor);
}

// A producer can convert an entire matrix and restore a slice or transpose
// over that allocation before returning its result.
py::object DescribeView(const py::handle &matrix, const ShapeVector &shape, const ShapeVector &strides, size_t offset) {
  const auto base = mindspore::tensor::ConvertToTensor(matrix);
  if (!base || base->format() != Format::FRACTAL_NZ || !base->storage_info()) {
    throw py::value_error("Expected an NZ matrix.");
  }
  auto view = std::make_shared<mindspore::tensor::Tensor>(base->data_type(), shape, base->device_address());
  view->set_format(Format::FRACTAL_NZ);
  view->set_storage_info(std::make_shared<mindspore::TensorStorageInfo>(
    shape, strides, offset, base->storage_info()->ori_shape, base->stride(), strides == base->stride()));
  return mindspore::tensor::PackTensorToPyObject(view);
}
}  // namespace

PYBIND11_MODULE(MS_EXTENSION_NAME, m) {
  m.def("describe_storage", &DescribeStorage);
  m.def("describe_view", &DescribeView);
}
