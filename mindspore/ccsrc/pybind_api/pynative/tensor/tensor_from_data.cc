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

#include "pybind_api/pynative/tensor/tensor_py.h"

#include <memory>
#include <optional>
#include <string>

#include "include/pynative/forward/pyboost/arg_handler_py.h"
#include "include/pynative/forward/pyboost/forward_task.h"
#include "include/pynative/utils/pyboost/functions/composite/composite_utils.h"
#include "include/pynative/utils/pyboost/functions/composite/to_device.h"
#include "include/pynative/utils/pynative_utils.h"
#include "include/pynative/utils/runtime/pynative_async_task.h"
#include "include/runtime/pipeline/pipeline.h"
#include "include/utils/pynative/dispatch/ms_dispatch.h"
#include "include/utils/pynative/dispatch/ms_dispatch_py_obj.h"
#include "ir/dtype/number.h"
#include "pynative/backward/grad_utils.h"
#include "utils/shape_utils.h"

namespace mindspore::tensor {
namespace {
using device::DeviceType;

TypePtr GetFactoryDtype(const py::object &dtype, const char *name) {
  if (dtype.is_none()) {
    return nullptr;
  }
  if (py::isinstance<Type>(dtype)) {
    auto type = py::cast<TypePtr>(dtype);
    auto number = type->cast<NumberPtr>();
    if (number != nullptr && number->nbits() > 0) {
      return type;
    }
  }
  MS_EXCEPTION(TypeError) << "The '" << name << "' option must be a MindSpore numeric or bool dtype.";
}

TypeId GetDefaultFactoryDtype(const py::object &dtype) {
  auto type = GetFactoryDtype(dtype, "default_dtype");
  auto type_id = type == nullptr ? kNumberTypeFloat32 : type->type_id();
  if (type_id != kNumberTypeFloat32 && type_id != kNumberTypeFloat64 && type_id != kNumberTypeFloat16 &&
      type_id != kNumberTypeBFloat16) {
    MS_EXCEPTION(TypeError) << "The 'default_dtype' option must be a floating point dtype.";
  }
  return type_id;
}

std::optional<Int64ImmPtr> GetFactoryDevice(const py::object &device) {
  if (device.is_none()) {
    return std::nullopt;
  }
  if (!PyUnicode_Check(device.ptr())) {
    MS_EXCEPTION(TypeError) << "The 'device' option must be a string.";
  }
  const auto value = pynative::ConvertEnumArg("_tensor_from_data", "device", device.cast<std::string>());
  return std::make_shared<Int64Imm>(value);
}

void CheckFactoryGradDtype(bool requires_grad, const TypePtr &dtype) {
  const auto number = dtype == nullptr ? nullptr : dtype->cast<NumberPtr>();
  if (number == nullptr || number->nbits() == 0) {
    MS_EXCEPTION(TypeError) << "Expected a Tensor with a numeric or bool dtype.";
  }
  if (requires_grad && !number->IsFloatingPoint() && !number->IsComplex()) {
    MS_EXCEPTION(RuntimeError) << "Only floating point and complex Tensor dtypes can have requires_grad=True.";
  }
}

TensorPtr InitializeFactoryLeaf(const TensorPtr &result, bool requires_grad) {
  // Internal InplaceCopy version updates refer to its old counter.
  result->set_version(Version());
  if (requires_grad) {
    (void)pynative::AutoGradUtil::SetValueGradInfo(result, InputType::kInput);
  }
  return result;
}

TensorPtr CopyToDevice(const TensorPtr &data, const std::optional<Int64ImmPtr> &device, TypeId dtype) {
  const auto source = data->device_type();
  const auto target = kernel::pyboost::GetDeviceName(data, device);
  if (target == DeviceType::kMeta) {
    if (IsDynamic(data->shape())) {
      MS_EXCEPTION(ValueError) << "_tensor_from_data requires a concrete input shape.";
    }
  } else if (source != DeviceType::kCPU && source != DeviceType::kAscend && source != DeviceType::kMeta) {
    MS_EXCEPTION(RuntimeError) << "_tensor_from_data supports Tensor inputs on CPU, Ascend and meta.";
  }

  // Keep the current stream, but do not record the factory's copy in the source graph.
  auto context = pynative::CapturePyNativeThreadContext();
  const auto execution_device = target == DeviceType::kAscend ? target : source;
  context.op_status = kernel::pyboost::OpStatus(true, execution_device);
  context.op_require_grad = false;
  context.enable_grad = false;
  pynative::PyNativeThreadContextGuard thread_guard(context);
  return kernel::pyboost::to_device(data, device, std::make_shared<Int64Imm>(static_cast<int64_t>(dtype)),
                                    std::make_shared<BoolImm>(false), std::make_shared<BoolImm>(true));
}

py::object CopyFactoryTensor(const TensorPtr &source, const std::optional<Int64ImmPtr> &device, TypeId dtype,
                             bool requires_grad, bool run_inline) {
  auto copy = [source, device, dtype, requires_grad]() {
    return InitializeFactoryLeaf(CopyToDevice(source, device, dtype), requires_grad);
  };
  if (run_inline || !runtime::Pipeline::Get().frontend_stage()->CanPush()) {
    return PackTensorToPyObject(copy());
  }

  // Preserve frontend order with alias writes. Publish only after the new leaf is fully initialized.
  auto run_info = std::make_shared<pynative::FrontendOpRunInfo>();
  run_info->base_op_run_info.op_name = "_tensor_from_data";
  run_info->stub_output = std::make_shared<stub::StubNode>();
  pynative::DispatchOp(std::make_shared<pynative::FrontendTask>(
    [copy](const pynative::FrontendOpRunInfoPtr &op) { op->stub_output->SetValue(copy()); }, run_info));
  return py::reinterpret_steal<py::object>(PackStubTensor(run_info->stub_output));
}

py::object CopyFactoryInput(const py::object &data, const TypePtr &dtype, const std::optional<Int64ImmPtr> &device,
                            bool requires_grad) {
  // Resolve only this input to validate its dtype and determine which devices participate in the copy.
  auto source = ConvertPyObjectToTensor(data.ptr());
  if (source->has_ms_dispatch()) {
    // Keep the caller's dispatch state and Python subclass identity without retaining the object on the source.
    runtime::Pipeline::Get().WaitFrontend();
    source = pynative::WrapTensorWithSourcePyObj(source, data);
  }
  const auto target_dtype = dtype == nullptr ? source->Dtype() : dtype;
  CheckFactoryGradDtype(requires_grad, target_dtype);
  if (source->device_address() == nullptr) {
    MS_EXCEPTION(RuntimeError) << "_tensor_from_data cannot copy an uninitialized Tensor. Call Tensor.init_data first.";
  }

  // A later storage or shape change must wait for pending readers of the source.
  source->set_need_pipeline_sync(true);
  const auto source_device = source->device_type();
  const auto target_device = kernel::pyboost::GetDeviceName(source, device);
  const bool run_inline = source->has_ms_dispatch() || source_device == DeviceType::kMeta;
  auto output = CopyFactoryTensor(source, device, target_dtype->type_id(), requires_grad, run_inline);
  // On Ascend, the same stream orders the copy before later writes. Meta targets require no data transfer.
  if (source_device == DeviceType::kCPU && target_device == DeviceType::kCPU) {
    // Finish the CPU copy on the backend queue before callers can modify the source through a shared NumPy array.
    runtime::Pipeline::Get().WaitBackend();
  } else if (target_device != DeviceType::kMeta && source_device != target_device) {
    // With non_blocking=false, the blocking memcpy runs on the launch queue. Waiting for the backend alone
    // can return before H2D finishes reading the CPU source or D2H finishes writing the CPU destination.
    runtime::Pipeline::Get().WaitForward();
  }
  return output;
}

py::object CreateFromNumericData(const py::object &data, const TypePtr &dtype, const std::optional<Int64ImmPtr> &device,
                                 TypeId default_dtype, bool requires_grad, bool pin_memory) {
  const auto target = device.has_value() ? kernel::pyboost::GetDeviceName(nullptr, device) : DeviceType::kCPU;
  const bool metadata_only = target == DeviceType::kMeta;
  auto [array, target_dtype] = PrepareNumericData(data, dtype, default_dtype, metadata_only);
  CheckFactoryGradDtype(requires_grad, target_dtype);
  if (metadata_only) {
    return PackTensorToPyObject(InitializeFactoryLeaf(MakeMetaTensor(array, target_dtype), requires_grad));
  }

  auto tensor = MakeTensor(array, target_dtype);
  if (pin_memory) {
    tensor = TensorPybind::MakePinMemoryTensor(TensorPy(tensor));
    if (!TensorPybind::IsPinned(TensorPy(tensor))) {
      MS_EXCEPTION(RuntimeError) << "No pinned CPU allocator is available for _tensor_from_data.";
    }
  }
  if (target == DeviceType::kCPU) {
    return PackTensorToPyObject(InitializeFactoryLeaf(tensor, requires_grad));
  }
  // A numeric transfer under a dispatch mode needs the caller's thread-local guard.
  return CopyFactoryTensor(tensor, device, tensor->data_type(), requires_grad, pynative::ShouldDispatch(tensor));
}

py::object TensorFromData(const py::object &data, const py::object &dtype, const py::object &device,
                          const py::object &requires_grad, const py::object &pin_memory,
                          const py::object &default_dtype) {
  if (!PyBool_Check(requires_grad.ptr())) {
    MS_EXCEPTION(TypeError) << "The 'requires_grad' option must be a bool.";
  }
  if (!PyBool_Check(pin_memory.ptr())) {
    MS_EXCEPTION(TypeError) << "The 'pin_memory' option must be a bool.";
  }
  const bool gradient = requires_grad.ptr() == Py_True;
  const bool pinned = pin_memory.ptr() == Py_True;
  const bool is_tensor = IsTensorPy(data);
  if (pinned && is_tensor) {
    MS_EXCEPTION(RuntimeError) << "Cannot pin memory when constructing a Tensor from an existing Tensor.";
  }
  if (pinned && py::isinstance<py::array>(data)) {
    MS_EXCEPTION(RuntimeError) << "Cannot pin memory when constructing a Tensor from a NumPy array.";
  }

  const auto type = GetFactoryDtype(dtype, "dtype");
  const auto target_device = GetFactoryDevice(device);
  const auto default_type = GetDefaultFactoryDtype(default_dtype);
  auto output = is_tensor ? CopyFactoryInput(data, type, target_device, gradient)
                          : CreateFromNumericData(data, type, target_device, default_type, gradient, pinned);
  if (!output) {
    throw py::error_already_set();
  }
  return output;
}
}  // namespace

void RegisterTensorFromData(py::module *m) {
  m->def("_tensor_from_data", &TensorFromData, py::arg("data"), py::kw_only(), py::arg("dtype") = py::none(),
         py::arg("device") = py::none(), py::arg("requires_grad") = false, py::arg("pin_memory") = false,
         py::arg("default_dtype") = py::none());
}
}  // namespace mindspore::tensor
