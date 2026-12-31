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
#include "include/utils/tensor_py.h"

namespace {
// Describe a single allocation without converting or reading its contents.
py::tuple Layouts(const py::handle &buffer) {
  const auto raw = mindspore::tensor::ConvertToTensor(buffer);
  if (!raw || !raw->device_address()) {
    throw py::type_error("Expected a tensor with device storage.");
  }
  auto describe = [&raw](mindspore::Format format) {
    auto view = std::make_shared<mindspore::tensor::Tensor>(raw->data_type(), raw->shape(), raw->device_address());
    view->set_format(format);
    return mindspore::tensor::PackTensorToPyObject(view);
  };
  return py::make_tuple(describe(mindspore::Format::ND), describe(mindspore::Format::NCHW),
                        describe(mindspore::Format::NHWC), describe(mindspore::Format::NC1HWC0));
}
}  // namespace

PYBIND11_MODULE(MS_EXTENSION_NAME, m) { m.def("layouts", &Layouts); }
