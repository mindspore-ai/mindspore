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

#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "include/pynative/forward/pyboost/arg_handler_py.h"
#include "include/pynative/forward/pyboost/forward_task.h"
#include "include/pynative/utils/pyboost/functions/composite/composite_utils.h"
#include "include/pynative/utils/pyboost/functions/composite/to_copy.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/pynative/utils/pynative_utils.h"
#include "include/pynative/utils/runtime/op_runner.h"
#include "include/pynative/utils/runtime/pynative_async_task.h"
#include "include/runtime/pipeline/pipeline.h"
#include "include/utils/exception.h"
#include "include/utils/pynative/dispatch/ms_dispatch.h"
#include "include/utils/pynative/dispatch/ms_dispatch_py_obj.h"
#include "include/utils/pynative/variable.h"
#include "ir/dtype/number.h"
#include "mindspore/ops/include/view/view_strides_calculator.h"
#include "pybind_api/pynative/pynative_api.h"
#include "pybind_api/pynative/tensor/tensor_api/auto_generate/tensor_api.h"
#include "pynative/backward/grad_utils.h"
#include "utils/shape_utils.h"

namespace mindspore::tensor {
namespace {
using device::DeviceType;

struct FactoryOptions {
  TypePtr dtype;
  std::optional<Int64ImmPtr> device;
  TypeId default_dtype;
  bool force_copy;
  bool requires_grad{false};
  bool pin_memory{false};

  DeviceType ResolveTargetDevice(DeviceType default_device = DeviceType::kCPU) const {
    return device ? kernel::pyboost::GetDeviceName(nullptr, device) : default_device;
  }

  bool CanReuseInput(const TensorPtr &input, DeviceType target) const {
    return !force_copy && input->device_type() == target && (!dtype || input->data_type() == dtype->type_id());
  }
};

bool ParseBoolArg(const py::handle &value, const char *name) {
  if (!PyBool_Check(value.ptr())) {
    MS_EXCEPTION(TypeError) << "The '" << name << "' option must be a bool.";
  }
  return value.ptr() == Py_True;
}

TypePtr ParseDtypeArg(const py::handle &dtype, const char *name) {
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

TypeId ParseDefaultDtype(const py::object &dtype) {
  auto type = ParseDtypeArg(dtype, "default_dtype");
  auto type_id = type == nullptr ? kNumberTypeFloat32 : type->type_id();
  if (type_id != kNumberTypeFloat32 && type_id != kNumberTypeFloat64 && type_id != kNumberTypeFloat16 &&
      type_id != kNumberTypeBFloat16) {
    MS_EXCEPTION(TypeError) << "The 'default_dtype' option must be a floating point dtype.";
  }
  return type_id;
}

Int64ImmPtr DeviceNameToEnum(const std::string &name) {
  return std::make_shared<Int64Imm>(pynative::ConvertEnumArg("Tensor", "device", name));
}

std::optional<Int64ImmPtr> ParseDeviceArg(const py::handle &device) {
  if (device.is_none()) {
    return std::nullopt;
  }
  if (!PyUnicode_Check(device.ptr())) {
    MS_EXCEPTION(TypeError) << "The 'device' option must be a string.";
  }
  return DeviceNameToEnum(device.cast<std::string>());
}

void CheckDtypeForGrad(bool requires_grad, const TypePtr &dtype) {
  const auto number = dtype == nullptr ? nullptr : dtype->cast<NumberPtr>();
  if (number == nullptr || number->nbits() == 0) {
    MS_EXCEPTION(TypeError) << "Expected a Tensor with a numeric or bool dtype.";
  }
  if (requires_grad && !pynative::autograd::impl::IsDifferentiable(number->type_id())) {
    MS_EXCEPTION(RuntimeError) << "Only floating point and complex Tensor dtypes can have requires_grad=True.";
  }
}

TensorPtr InitializeLeafTensor(const TensorPtr &result, bool requires_grad) {
  // Internal InplaceCopy version updates refer to its old counter.
  result->set_version(Version());
  if (requires_grad) {
    (void)pynative::AutoGradUtil::SetValueGradInfo(result, InputType::kInput);
  }
  return result;
}

TensorPtr CopyWithGradDisabled(const TensorPtr &data, const std::optional<Int64ImmPtr> &device, DeviceType target,
                               TypeId dtype) {
  const auto source = data->device_type();
  if (target == DeviceType::kMeta) {
    if (IsDynamic(data->shape())) {
      MS_EXCEPTION(ValueError) << "Tensor construction requires a concrete input shape.";
    }
  } else if (source != DeviceType::kCPU && source != DeviceType::kAscend && source != DeviceType::kMeta) {
    MS_EXCEPTION(RuntimeError) << "Tensor construction supports Tensor inputs on CPU, Ascend and meta.";
  }

  // Keep the current stream, but do not record the factory's copy in the source graph.
  auto context = pynative::CapturePyNativeThreadContext();
  const auto execution_device = target == DeviceType::kAscend ? target : source;
  context.op_status = kernel::pyboost::OpStatus(true, execution_device);
  context.op_require_grad = false;
  context.enable_grad = false;
  pynative::PyNativeThreadContextGuard thread_guard(context);
  return kernel::pyboost::to_copy(data, device, std::make_shared<Int64Imm>(static_cast<int64_t>(dtype)),
                                  std::make_shared<BoolImm>(false));
}

py::object CopyAsLeaf(const TensorPtr &source, const FactoryOptions &options, DeviceType target, TypeId dtype) {
  auto copy_as_leaf = [source, device = options.device, target, dtype, requires_grad = options.requires_grad]() {
    auto result = CopyWithGradDisabled(source, device, target, dtype);
    return InitializeLeafTensor(result, requires_grad);
  };
  // The frontend task inherits the dispatch switch, but the Python mode stack belongs to the caller.
  if (pynative::ShouldDispatch(source) || source->device_type() == DeviceType::kMeta ||
      !runtime::Pipeline::Get().frontend_stage()->CanPush()) {
    return PackTensorToPyObject(copy_as_leaf());
  }

  // Preserve frontend order with alias writes. Publish only after the new leaf is fully initialized.
  auto run_info = std::make_shared<pynative::FrontendOpRunInfo>();
  run_info->base_op_run_info.op_name = "TensorFromData";
  run_info->stub_output = std::make_shared<stub::StubNode>();
  pynative::DispatchOp(std::make_shared<pynative::FrontendTask>(
    [copy_as_leaf](const pynative::FrontendOpRunInfoPtr &op) { op->stub_output->SetValue(copy_as_leaf()); }, run_info));
  return py::reinterpret_steal<py::object>(PackStubTensor(run_info->stub_output));
}

void WaitForHostCopyIfNeeded(DeviceType source_device, DeviceType target_device) {
  // On Ascend, the same stream orders the copy before later writes. Meta targets require no data transfer.
  if (source_device == DeviceType::kCPU && target_device == DeviceType::kCPU) {
    // Finish the CPU copy on the backend queue before callers can modify the source through a shared NumPy array.
    runtime::Pipeline::Get().WaitBackend();
  } else if (target_device != DeviceType::kMeta && source_device != target_device) {
    // With non_blocking=false, the blocking memcpy runs on the launch queue. Waiting for the backend alone
    // can return before H2D finishes reading the CPU source or D2H finishes writing the CPU destination.
    runtime::Pipeline::Get().WaitForward();
  }
}

py::object CreateFromTensor(const py::object &data, const FactoryOptions &options) {
  if (options.pin_memory) {
    MS_EXCEPTION(RuntimeError) << "Cannot pin memory when constructing a Tensor from an existing Tensor.";
  }
  // as_tensor without conversion options can return even a pending Tensor without resolving its stub.
  if (!options.force_copy && !options.device && !options.dtype) {
    return data;
  }
  auto source = ConvertPyObjectToTensor(data.ptr());
  if (source->device_address() == nullptr) {
    MS_EXCEPTION(RuntimeError) << "Cannot construct from an uninitialized Tensor. Call Tensor.init_data first.";
  }
  const auto source_device = source->device_type();
  const auto target = options.ResolveTargetDevice(source_device);
  // The asynchronous Tensor.to binding would allocate another Python wrapper even for a no-op.
  if (options.CanReuseInput(source, target)) {
    return data;
  }

  const auto dtype = options.dtype == nullptr ? source->Dtype() : options.dtype;
  source->set_need_pipeline_sync(true);
  py::object output;
  if (options.force_copy) {
    CheckDtypeForGrad(options.requires_grad, dtype);
    if (source->has_ms_dispatch() && pynative::ms_dispatch_enabled()) {
      runtime::Pipeline::Get().WaitFrontend();
      source = pynative::WrapTensorWithSourcePyObj(source, data);
    }
    output = CopyAsLeaf(source, options, target, dtype->type_id());
  } else {
    // as_tensor uses the ordinary Tensor.to binding to preserve the input's gradient history and fallback.
    const auto args = py::make_tuple(device::GetDeviceNameByType(target), dtype);
    output = py::reinterpret_steal<py::object>(TensorMethodTo(data.ptr(), args.ptr(), nullptr));
  }
  if (!output) {
    throw py::error_already_set();
  }
  WaitForHostCopyIfNeeded(source_device, target);
  return output;
}

ShapeVector GetNumpyElementStrides(const py::array &array) {
  ShapeVector strides;
  strides.reserve(array.ndim());
  const auto item_size = array.itemsize();
  for (py::ssize_t axis = 0; axis < array.ndim(); ++axis) {
    const auto bytes = array.strides(axis);
    if (bytes < 0 || bytes % item_size != 0) {
      MS_EXCEPTION(ValueError) << "NumPy strides must be non-negative multiples of the element size.";
    }
    strides.push_back(bytes / item_size);
  }
  return strides;
}

TensorPtr MakeTensorFromNumpyView(const py::array &array) {
  // Kernels read shared storage in native byte order, even when NumPy can round-trip the original dtype.
  if (array.itemsize() <= 0 || !py::cast<bool>(array.dtype().attr("isnative"))) {
    MS_EXCEPTION(ValueError) << "Tensor data must use the native byte order and a positive element size.";
  }
  const ShapeVector shape(array.shape(), array.shape() + array.ndim());
  const auto strides = GetNumpyElementStrides(array);
  if ((array.flags() & py::array::c_style) != 0) {
    auto tensor = MakeTensorOfNumpy(array);
    // Empty and singleton axes can have non-default strides without needing a contiguous copy.
    const auto default_strides = tensor->stride();
    if (strides != default_strides) {
      tensor->set_storage_info(std::make_shared<TensorStorageInfo>(shape, strides, shape, default_strides, true));
    }
    return tensor;
  }

  // array.data() already includes the slice offset. Keep the array alive as the owner of the storage.
  const auto span = array.size() == 0 ? 0 : ops::ComputeStorageNelements(0, shape, strides);
  if (span > std::numeric_limits<py::ssize_t>::max() / array.itemsize()) {
    MS_EXCEPTION(ValueError) << "NumPy strides exceed the supported storage size.";
  }
  const py::array storage(array.dtype(), {span}, {array.itemsize()}, array.data(), array);
  const auto backing = MakeTensorOfNumpy(storage);
  const auto info = std::make_shared<TensorStorageInfo>(shape, strides, backing->shape(), backing->stride(),
                                                        ops::IsContiguous(shape, strides));
  std::vector<TensorPtr> outputs;
  kernel::pyboost::PyBoostUtils::CreateOutputTensor(runtime::OpRunner::GetDeviceContext(DeviceType::kCPU), backing,
                                                    info, &outputs);
  return outputs.front();
}

py::object PackSharedNumpyTensor(const py::array &array, const TensorPtr &view) {
  if (!array.writeable() &&
      PyErr_WarnEx(PyExc_UserWarning, "The NumPy array is not writable. Do not write through the shared Tensor.", 1)) {
    throw py::error_already_set();
  }
  return PackTensorToPyObject(view);
}

py::object CreateFromNumpyArray(const py::array &array, const FactoryOptions &options) {
  if (options.pin_memory) {
    MS_EXCEPTION(RuntimeError) << "Cannot pin memory when constructing a Tensor from a NumPy array.";
  }
  const auto target = options.ResolveTargetDevice();
  const auto source = MakeTensorFromNumpyView(array);
  const auto dtype = options.dtype == nullptr ? source->Dtype() : options.dtype;
  CheckDtypeForGrad(options.requires_grad, dtype);
  if (options.CanReuseInput(source, target)) {
    return PackSharedNumpyTensor(array, source);
  }
  auto output = CopyAsLeaf(source, options, target, dtype->type_id());
  WaitForHostCopyIfNeeded(DeviceType::kCPU, target);
  return output;
}

py::object CreateFromNumericData(const py::object &data, const FactoryOptions &options) {
  const auto target = options.ResolveTargetDevice();
  const bool metadata_only = target == DeviceType::kMeta;
  auto [array, target_dtype] = PrepareNumericData(data, options.dtype, options.default_dtype, metadata_only);
  CheckDtypeForGrad(options.requires_grad, target_dtype);
  if (metadata_only) {
    return PackTensorToPyObject(InitializeLeafTensor(MakeMetaTensor(array, target_dtype), options.requires_grad));
  }

  auto tensor = MakeTensor(array, target_dtype);
  if (options.pin_memory) {
    tensor = TensorPybind::MakePinMemoryTensor(TensorPy(tensor));
    if (!TensorPybind::IsPinned(TensorPy(tensor))) {
      MS_EXCEPTION(RuntimeError) << "No pinned CPU allocator is available for Tensor construction.";
    }
  }
  if (target == DeviceType::kCPU) {
    return PackTensorToPyObject(InitializeLeafTensor(tensor, options.requires_grad));
  }
  return CopyAsLeaf(tensor, options, target, tensor->data_type());
}

py::object InternalTensorFromData(const py::object &data, const FactoryOptions &options) {
  if (IsTensorPy(data)) {
    return CreateFromTensor(data, options);
  }
  if (py::isinstance<py::array>(data)) {
    return CreateFromNumpyArray(py::reinterpret_borrow<py::array>(data), options);
  }
  return CreateFromNumericData(data, options);
}

py::object TensorCtor(const py::object &data, const py::object &dtype, const py::object &device,
                      const py::object &requires_grad, const py::object &pin_memory, const py::object &default_dtype) {
  const FactoryOptions options{ParseDtypeArg(dtype, "dtype"),
                               ParseDeviceArg(device),
                               ParseDefaultDtype(default_dtype),
                               /*force_copy=*/true,
                               ParseBoolArg(requires_grad, "requires_grad"),
                               ParseBoolArg(pin_memory, "pin_memory")};
  return InternalTensorFromData(data, options);
}

py::object AsTensor(const py::object &data, const py::object &dtype, const py::object &device,
                    const py::object &default_dtype) {
  const FactoryOptions options{ParseDtypeArg(dtype, "dtype"), ParseDeviceArg(device), ParseDefaultDtype(default_dtype),
                               /*force_copy=*/false};
  return InternalTensorFromData(data, options);
}
}  // namespace

py::object TensorPybind::FromNumpy(const py::array &array) {
  return PackSharedNumpyTensor(array, MakeTensorFromNumpyView(array));
}

py::object TensorPybind::NewTensor(py::handle self, const py::object &data, py::handle dtype, py::handle device,
                                   py::handle requires_grad) {
  auto type = ParseDtypeArg(dtype, "dtype");
  auto target = ParseDeviceArg(device);
  // Resolve the receiver only when an option needs to be inherited from it.
  if (type == nullptr || !target) {
    const auto reference = ConvertPyObjectToTensor(self.ptr());
    if (type == nullptr) {
      type = reference->Dtype();
    }
    if (!target) {
      target = DeviceNameToEnum(device::GetDeviceNameByType(reference->device_type()));
    }
  }
  const FactoryOptions options{type, target, type->type_id(), /*force_copy=*/true,
                               ParseBoolArg(requires_grad, "requires_grad")};
  return InternalTensorFromData(data, options);
}

void RegTensorFactories(py::module *m) {
  m->def("_tensor_ctor", &TensorCtor, py::arg("data"), py::kw_only(), py::arg("dtype") = py::none(),
         py::arg("device") = py::none(), py::arg("requires_grad") = false, py::arg("pin_memory") = false,
         py::arg("default_dtype") = py::none());
  m->def("_as_tensor", &AsTensor, py::arg("data"), py::kw_only(), py::arg("dtype") = py::none(),
         py::arg("device") = py::none(), py::arg("default_dtype") = py::none());
}
}  // namespace mindspore::tensor
