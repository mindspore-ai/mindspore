/**
 * Copyright 2025-2026 Huawei Technologies Co., Ltd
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

#include <complex>
#include <algorithm>
#include <vector>
#include <map>
#include <tuple>
#include <string>
#include <memory>
#include <utility>

#include "ir/tensor_new.h"
#include "pybind11/complex.h"
#include "pybind_api/pynative/tensor/tensor_py.h"
#include "ir/tensor.h"
#include "include/utils/tensor_py.h"
#include "abstract/abstract_value.h"
#include "pybind_api/pynative/tensor/tensor_index_py.h"
#include "tools/profiler/profiler.h"
#include "ir/tensor_data.h"
#include "utils/ms_context.h"
#include "utils/device_manager_conf.h"
#include "pybind_api/pynative/tensor/tensor_register/tensor_func_reg.h"
#include "pybind_api/pynative/tensor/tensor_register/auto_generate/tensor_py_gen.h"
#include "include/utils/pynative/adapter.h"
#include "include/utils/exception.h"
#include "include/utils/pyobj_manager.h"
#include "include/utils/python_attr.h"
#include "include/runtime/pipeline/pipeline.h"
#include "include/pynative/utils/runtime/op_executor.h"
#include "include/frontend/jit/trace/trace_recorder_interface.h"
#include "pybind_api/pynative/tensor/storage/storage_py.h"
#include "mindspore/ccsrc/pynative/backward/backward_node_py.h"
#include "pynative/backward/grad_utils.h"
#include "include/pynative/forward/pyboost/converter.h"
#include "include/pynative/forward/pyboost/fallback.h"
#include "include/utils/pynative/dispatch/ms_dispatch.h"
#include "include/utils/pynative/dispatch/ms_dispatch_py_obj.h"
#include "mindspore/ops/include/view/view_strides_calculator.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/pynative/utils/runtime/op_runner.h"

namespace mindspore {
namespace tensor {
namespace {
enum kSetId : int { kSetEmpty = 0, kSetStorage, kSetStorageCustom, kSetTensor, kSetTensorCustom };
void CheckDtypeConsistency(const TypeId &dst_dtype, const TypeId &src_dtype, bool is_src_storage) {
  if (dst_dtype == src_dtype) {
    return;
  }
  if (is_src_storage) {
    MS_LOG(EXCEPTION) << "Expected a Storage of type " << TypeIdToString(dst_dtype) << " but got type "
                      << TypeIdToString(src_dtype) << " for argument 0 'storage'";
  } else {
    MS_LOG(EXCEPTION) << "Could not set tensor of type " << TypeIdToString(src_dtype) << " to a tensor of type "
                      << TypeIdToString(dst_dtype);
  }
}

std::tuple<int64_t, std::vector<int64_t>, std::vector<int64_t>> GetCustomTuple(const pynative::ParserArgs &parse_args) {
  const auto py_shape_obj = py::reinterpret_borrow<py::object>(parse_args.arg_list_[2]);
  const std::vector<int64_t> shape = py::cast<std::vector<int64_t>>(py_shape_obj);

  const std::vector<int64_t> stride = [&]() -> std::vector<int64_t> {
    if (parse_args.arg_list_[3] == Py_None) {
      return ops::GetOriStrides(shape);
    }
    const auto py_stride_obj = py::reinterpret_borrow<py::object>(parse_args.arg_list_[3]);
    return py::cast<std::vector<int64_t>>(py_stride_obj);
  }();

  const int64_t storage_offset = py::cast<int64_t>(py::reinterpret_borrow<py::object>(parse_args.arg_list_[1]));
  return {storage_offset, shape, stride};
}

void SwapDevicePointer(const DevicePointerPtr &source_storage_device_pointer,
                       const DeviceAddressPtr &expand_size_device_address) {
  void *temp_ptr = source_storage_device_pointer->ptr();
  DevicePointer::Deleter temp_deleter = source_storage_device_pointer->deleter();
  std::shared_ptr<AddressAllocator> temp_allocator = source_storage_device_pointer->allocator();
  bool temp_from_mem_pool = source_storage_device_pointer->from_mem_pool();

  source_storage_device_pointer->set_ptr(expand_size_device_address->GetDevicePtr());
  source_storage_device_pointer->set_deleter(expand_size_device_address->device_pointer()->deleter());
  source_storage_device_pointer->set_allocator(expand_size_device_address->allocator());
  source_storage_device_pointer->set_from_mem_pool(expand_size_device_address->from_mem_pool());

  const DevicePointerPtr &expand_size_device_pointer = expand_size_device_address->device_pointer();
  expand_size_device_pointer->set_ptr(temp_ptr);
  expand_size_device_pointer->set_deleter(temp_deleter);
  expand_size_device_pointer->set_allocator(temp_allocator);
  expand_size_device_pointer->set_from_mem_pool(temp_from_mem_pool);
  expand_size_device_address->set_device_pointer(source_storage_device_pointer);
}

std::pair<DeviceAddressPtr, TensorStorageInfoPtr> CreateSourceStorageDeviceAddr(
  const tensor::TensorPtr &base_tensor, const DeviceContext *device_context, int64_t storage_offset,
  const std::vector<int64_t> &shape, const std::vector<int64_t> &stride, const Storage &source_storage) {
  const auto &source_dtype = source_storage.GetTypeId();
  int64_t bytes_size = source_storage.NBytes();
  const std::string &device_name = source_storage.device();
  int64_t new_bytes_size = ops::ComputeStorageNelements(storage_offset, shape, stride) *
                           SizeToLong(GetTypeByte(TypeIdToType(base_tensor->data_type())));
  device::DeviceAddressPtr source_device_address;
  if (new_bytes_size <= bytes_size) {
    source_device_address = std::make_shared<device::DeviceAddress>(
      nullptr, bytes_size, device_context->GetDeviceType(), source_storage.GetStreamId());
    MS_EXCEPTION_IF_NULL(source_device_address);
    source_device_address->set_device_pointer(source_storage.GetDevicePointer());
  } else {
    source_device_address = std::make_shared<device::DeviceAddress>(
      nullptr, new_bytes_size, device_context->GetDeviceType(), source_storage.GetStreamId());
    if (!device_context->device_res_manager_->AllocateMemory(source_device_address.get())) {
      MS_LOG(EXCEPTION) << "Allocate dynamic workspace memory failed";
    }
    if (!SyncCopy(source_device_address, source_storage.GetDeviceAddress(), source_storage.GetStreamId())) {
      MS_LOG(EXCEPTION) << "Sync device to device failed.";
    }
    const auto &source_storage_device_pointer = source_storage.GetDevicePointer();
    SwapDevicePointer(source_storage_device_pointer, source_device_address);
  }
  auto new_storage_info =
    ops::CheckSetStorageInfo(base_tensor, storage_offset, shape, stride, device_name, bytes_size, source_dtype);

  return {std::move(source_device_address), std::move(new_storage_info)};
}

std::pair<DeviceAddressPtr, TensorStorageInfoPtr> CreateSourceTensorDeviceAddr(
  const tensor::TensorPtr &base_tensor, const DeviceContext *device_context, int64_t storage_offset,
  const std::vector<int64_t> &shape, const std::vector<int64_t> &stride, const TensorPtr &source_tensor) {
  const auto &source_dtype = source_tensor->data_type();
  const auto &device_address = source_tensor->device_address();
  int64_t bytes_size = static_cast<int64_t>(device_address->GetSize());
  const auto &device_type = device_address->GetDeviceType();
  const std::string &device_name = device::GetDeviceNameByType(device_type);
  int64_t new_bytes_size = ops::ComputeStorageNelements(storage_offset, shape, stride) *
                           SizeToLong(GetTypeByte(TypeIdToType(base_tensor->data_type())));
  device::DeviceAddressPtr source_device_address;
  if (new_bytes_size <= bytes_size) {
    source_device_address = std::make_shared<device::DeviceAddress>(
      nullptr, bytes_size, device_context->GetDeviceType(), device_address->stream_id());
    MS_EXCEPTION_IF_NULL(source_device_address);
    source_device_address->set_device_pointer(device_address->device_pointer());
  } else {
    source_device_address = std::make_shared<device::DeviceAddress>(
      nullptr, new_bytes_size, device_context->GetDeviceType(), device_address->stream_id());
    if (!device_context->device_res_manager_->AllocateMemory(source_device_address.get())) {
      MS_LOG(EXCEPTION) << "Allocate dynamic workspace memory failed";
    }
    if (!SyncCopy(source_device_address, device_address, device_address->stream_id())) {
      MS_LOG(EXCEPTION) << "Sync device to device failed.";
    }
    const auto &source_storage_device_pointer = device_address->device_pointer();
    SwapDevicePointer(source_storage_device_pointer, source_device_address);
  }
  auto new_storage_info =
    ops::CheckSetStorageInfo(base_tensor, storage_offset, shape, stride, device_name, bytes_size, source_dtype);

  return {std::move(source_device_address), std::move(new_storage_info)};
}

void SetEmpty(TensorPtr &base_tensor, const DeviceContext *device_context) {
  auto source_device_address = std::make_shared<device::DeviceAddress>(nullptr, 0, device_context->GetDeviceType(),
                                                                       base_tensor->device_address()->stream_id());
  MS_EXCEPTION_IF_NULL(source_device_address);
  base_tensor->set_(std::move(source_device_address), nullptr, {0});
}

void SetStorage(TensorPtr &base_tensor, const pynative::ParserArgs &parse_args, const DeviceContext *device_context) {
  const Storage &source_storage = StoragePy_Unpack(parse_args.arg_list_[0]);
  CheckDtypeConsistency(base_tensor->data_type(), source_storage.GetTypeId(), true);
  int64_t new_size = static_cast<int64_t>(source_storage.NBytes() / base_tensor->DataItemSize());
  const std::vector<int64_t> shape = {new_size};
  const std::vector<int64_t> stride = {1};
  auto [source_device_address, new_storage_info] =
    CreateSourceStorageDeviceAddr(base_tensor, device_context, 0, shape, stride, source_storage);
  base_tensor->set_(std::move(source_device_address), new_storage_info, shape);
}

void SetStorageCustom(TensorPtr &base_tensor, const pynative::ParserArgs &parse_args,
                      const DeviceContext *device_context) {
  const Storage &source_storage = StoragePy_Unpack(parse_args.arg_list_[0]);
  CheckDtypeConsistency(base_tensor->data_type(), source_storage.GetTypeId(), true);
  const auto [storage_offset, shape, stride] = GetCustomTuple(parse_args);
  auto [source_device_address, new_storage_info] =
    CreateSourceStorageDeviceAddr(base_tensor, device_context, storage_offset, shape, stride, source_storage);
  base_tensor->set_(std::move(source_device_address), new_storage_info, shape);
}

void SetTensor(TensorPtr &base_tensor, const pynative::ParserArgs &parse_args, const DeviceContext *device_context) {
  PyType<TensorPy> *tensor_tmp = (PyType<TensorPy> *)parse_args.arg_list_[0];
  TensorPtr source_tensor = tensor_tmp->value.GetTensor();
  CheckDtypeConsistency(base_tensor->data_type(), source_tensor->data_type(), false);
  int64_t storage_offset = static_cast<int64_t>(source_tensor->storage_offset());
  const std::vector<int64_t> &shape = source_tensor->shape_c();
  const std::vector<int64_t> &stride = source_tensor->stride();
  auto [source_device_address, new_storage_info] =
    CreateSourceTensorDeviceAddr(base_tensor, device_context, storage_offset, shape, stride, source_tensor);
  base_tensor->set_(std::move(source_device_address), new_storage_info, shape);
}

void SetTensorCustom(TensorPtr &base_tensor, const pynative::ParserArgs &parse_args,
                     const DeviceContext *device_context) {
  PyType<TensorPy> *tensor_tmp = (PyType<TensorPy> *)parse_args.arg_list_[0];
  TensorPtr source_tensor = tensor_tmp->value.GetTensor();
  bool is_contiguous = source_tensor->is_contiguous();
  if (!is_contiguous) {
    MS_LOG(EXCEPTION) << "passed in tensor to be used as storage must be contiguous";
  }
  const auto [storage_offset, shape, stride] = GetCustomTuple(parse_args);
  const int64_t total_offset = static_cast<int64_t>(storage_offset + source_tensor->storage_offset());
  auto [source_device_address, new_storage_info] =
    CreateSourceTensorDeviceAddr(base_tensor, device_context, total_offset, shape, stride, source_tensor);
  base_tensor->set_(std::move(source_device_address), new_storage_info, shape);
}

TensorPtr TensorSet_(tensor::TensorPy &tensor, pynative::ParserArgs &parse_args) {
  TensorPtr base_tensor = tensor.GetTensor();
  runtime::Pipeline::Get().WaitForward();
  MS_EXCEPTION_IF_NULL(base_tensor);
  base_tensor->set_need_pipeline_sync(true);
  const DeviceContext *device_context =
    runtime::OpRunner::GetDeviceContext(base_tensor->device_address()->GetDeviceType());

  switch (parse_args.GetOvertLoadIndex()) {
    case kSetId::kSetEmpty: {
      // Set()
      SetEmpty(base_tensor, device_context);
      break;
    }
    case kSetId::kSetStorage: {
      // Set(storage source)
      SetStorage(base_tensor, parse_args, device_context);
      break;
    }
    case kSetId::kSetStorageCustom: {
      // Set(storage source, int storage_offset, tuple[int]|list[int] size, tuple[int]|list[int] stride=None)
      SetStorageCustom(base_tensor, parse_args, device_context);
      break;
    }
    case kSetId::kSetTensor: {
      // Set(tensor source)
      SetTensor(base_tensor, parse_args, device_context);
      break;
    }
    case kSetId::kSetTensorCustom: {
      // Set(tensor source, int storage_offset, tuple[int]|list[int] size, tuple[int]|list[int] stride=None)
      SetTensorCustom(base_tensor, parse_args, device_context);
      break;
    }
    default:
      MS_LOG(EXCEPTION) << "Parse function signature error";
      break;
  }
  base_tensor->set_need_pipeline_sync(true);
  base_tensor->set_contiguous_callback([](const tensor::TensorPtr &self) -> DeviceAddressPtr {
    return kernel::pyboost::PyBoostUtils::MakeContiguousDeviceAddress(self);
  });
  return base_tensor;
}
}  // namespace
PyTypeObject *TensorPyType = GetTensorPyType();
struct PyObjDeleter {
  void operator()(PyObject *object) const { Py_DECREF(object); }
};
using PyObjectPtr = std::unique_ptr<PyObject, PyObjDeleter>;
PyObjectPtr SafePtr1(PyObject *object) { return PyObjectPtr(object); }

namespace {
void UpdateBackwardNodeMetaData(const TensorPtr &tensor) {
  if (!tensor->is_leaf()) {
    return;
  }
  const auto &auto_grad_meta_data = tensor->auto_grad_meta_data();
  if (auto_grad_meta_data == nullptr) {
    return;
  }
  const auto grad_node = auto_grad_meta_data->UnsafeGetGradNodeImpl();
  if (grad_node == nullptr) {
    return;
  }
  const auto output_index = auto_grad_meta_data->output_index();
  auto &metadata = grad_node->mutable_metadata();
  MS_EXCEPTION_IF_CHECK_FAIL(output_index < metadata.size(), "Output index out of range of metadata!");
  metadata[output_index] =
    pynative::autograd::TensorMeta(tensor->shape(), tensor->Dtype(), tensor->stride(), tensor->storage_offset());
}
}  // namespace

// add for tensorpy
extern PyObject *TensorPython_get_shape(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (obj->value.has_side_effect()) {
    runtime::Pipeline::Get().WaitFrontend();
  }
  py::tuple shape_tuple = obj->value.GetPyTupleShape();
  return shape_tuple.release().ptr();  // change to PyObject*
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_getShape(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (obj->value.has_side_effect()) {
    runtime::Pipeline::Get().WaitFrontend();
  }
  ShapeVector shape_tuple = obj->value.GetShape();
  return py::cast(shape_tuple).release().ptr();  // change to PyObject*
  HANDLE_MS_EXCEPTION_END
}

extern int TensorPython_set_shape(PyObject *self, PyObject *list_obj, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  std::vector<int64_t> shape;
  if (!PyList_Check(list_obj)) {
    PyErr_SetString(PyExc_TypeError, "Expected a Python list.");
    return -1;
  }

  Py_ssize_t list_size = PyList_Size(list_obj);
  for (Py_ssize_t i = 0; i < list_size; ++i) {
    PyObject *item = PyList_GetItem(list_obj, i);
    if (!PyLong_Check(item)) {
      PyErr_SetString(PyExc_TypeError, "List items must be integers.");
      shape.clear();
      return -1;
    }
    int64_t value = PyLong_AsLongLong(item);
    if (value == -1 && PyErr_Occurred()) {
      shape.clear();
      return -1;
    }
    shape.push_back(value);
  }

  obj->value.GetTensor()->set_shape(shape);
  return 0;
  HANDLE_MS_EXCEPTION_RET_FAIL_END
}

// setter
extern PyObject *TensorPython_get_InitFinish(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  return PyBool_FromLong(obj->value.IsInitFinished() ? 1 : 0);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_ConstArg(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  return py::bool_(obj->value.IsConstArg()).release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_init(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  py::object init_obj = obj->value.GetInitializer();
  return init_obj.release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_device(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  std::string deviceString = TensorPybind::GetDevice(obj->value.GetTensor());
  return PyUnicode_FromString(deviceString.c_str());
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_ParentTensor(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  py::object parentTensor_obj = obj->value.GetParentTensor();
  return parentTensor_obj.release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_IndexOfParent(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  py::object indexOfParent_obj = obj->value.GetIndexOfParent();
  return indexOfParent_obj.release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_init_flag(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  return PyBool_FromLong(obj->value.GetTensor()->is_init() ? 1 : 0);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_dtype(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  TypePtr type_ptr = obj->value.GetTensor()->Dtype();
  return py::cast(type_ptr).release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_size(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  size_t size = obj->value.GetTensor()->DataSize();
  return PyLong_FromSize_t(size);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_itemsize(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  ssize_t itemsize = obj->value.GetTensor()->DataItemSize();
  return PyLong_FromSsize_t(itemsize);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_nbytes(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  size_t nbytes = obj->value.GetTensor()->DataNBytes();  // use DataNBytes()
  return PyLong_FromSize_t(nbytes);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_strides(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  auto py_strides = TensorPybind::GetPyTupleStrides(*(obj->value.GetTensor()));
  return py_strides.release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_paramInfo(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);

  return py::cast(obj->value.GetParamInfo()).release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_Virtual(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  return py::bool_(obj->value.IsVirtual()).release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_SymbolicShape(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  py::object symbolicShape = obj->value.GetSymbolicShape();
  return symbolicShape.release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern int TensorPython_set_ConstArg(PyObject *self, PyObject *value, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (!PyBool_Check(value)) {
    PyErr_SetString(PyExc_TypeError, "The init_flag property value must be a boolean.");
    return -1;
  }
  obj->value.SetConstArg(value == Py_True);
  return 0;
  HANDLE_MS_EXCEPTION_RET_FAIL_END
}

extern int TensorPython_set_init(PyObject *self, PyObject *value, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  py::object initializer_object = py::reinterpret_borrow<py::object>(value);
  obj->value.SetInitializer(initializer_object);
  return 0;
  HANDLE_MS_EXCEPTION_RET_FAIL_END
}

extern int TensorPython_set_ParentTensor(PyObject *self, PyObject *value, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  obj->value.SetParentTensor(py::reinterpret_borrow<py::object>(value));
  return 0;
  HANDLE_MS_EXCEPTION_RET_FAIL_END
}

extern int TensorPython_set_IndexOfParent(PyObject *self, PyObject *value, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  obj->value.SetIndexOfParent(py::reinterpret_borrow<py::object>(value));
  return 0;
  HANDLE_MS_EXCEPTION_RET_FAIL_END
}

extern int TensorPython_set_init_flag(PyObject *self, PyObject *value, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (!PyBool_Check(value)) {
    PyErr_SetString(PyExc_TypeError, "The init_flag property value must be a boolean.");
    return -1;
  }
  obj->value.GetTensor()->set_init_flag(value == Py_True);
  return 0;
  HANDLE_MS_EXCEPTION_RET_FAIL_END
}

extern int TensorPython_set_paramInfo(PyObject *self, PyObject *value, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  ParamInfoPtr paramInfo_object = py::cast<ParamInfoPtr>(value);
  obj->value.SetParamInfo(paramInfo_object);
  return 0;
  HANDLE_MS_EXCEPTION_RET_FAIL_END
}

extern int TensorPython_set_dtypeObj(PyObject *self, PyObject *value, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  TypePtr dtype_object = py::cast<TypePtr>(value);
  runtime::Pipeline::Get().WaitForward();
  obj->value.SetDtype(dtype_object);
  return 0;
  HANDLE_MS_EXCEPTION_RET_FAIL_END
}

extern int TensorPython_set_VirtualFlag(PyObject *self, PyObject *value, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (!PyBool_Check(value)) {
    PyErr_SetString(PyExc_TypeError, "The init_flag property value must be a boolean.");
    return -1;
  }
  obj->value.SetVirtualFlag(value == Py_True);
  return 0;
  HANDLE_MS_EXCEPTION_RET_FAIL_END
}

extern PyObject *TensorPython_get_grad(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (obj->value.has_side_effect()) {
    runtime::Pipeline::Get().WaitFrontend();
  }
  auto grad = obj->value.GetTensor()->grad();
  if (grad == nullptr) {
    Py_RETURN_NONE;
  }
  return tensor::PackTensor(grad);
  HANDLE_MS_EXCEPTION_END
}

extern int TensorPython_set_grad(PyObject *self, PyObject *value, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (obj->value.has_side_effect()) {
    runtime::Pipeline::Get().WaitFrontend();
  }
  if (!IsTensorPy(value) && value != Py_None) {
    MS_LOG(EXCEPTION) << "Value should be a tensor or none!";
  }
  if (value == Py_None) {
    obj->value.GetTensor()->set_grad(nullptr);
    return 0;
  }
  PyType<TensorPy> *grad_tensor_py = reinterpret_cast<PyType<TensorPy> *>(value);
  auto leaf_tensor = obj->value.GetTensor();
  auto grad_tensor = grad_tensor_py->value.GetTensor();
  if (leaf_tensor == grad_tensor) {
    MS_EXCEPTION(RuntimeError) << "A tensor cannot be assigned as its own gradient.";
  }
  if (grad_tensor->shape() != leaf_tensor->shape() || grad_tensor->data_type() != leaf_tensor->data_type()) {
    MS_LOG(EXCEPTION) << "The grad dtype and shape should be same as source tensor but got dtype: "
                      << grad_tensor->Dtype() << " vs " << leaf_tensor->Dtype() << " shape: " << grad_tensor->shape()
                      << " vs " << leaf_tensor->shape();
  }
  // The metadata owns the gradient. A tensor copy still shares its autograd metadata.
  const auto &meta = leaf_tensor->auto_grad_meta_data();
  if (meta != nullptr && meta == grad_tensor->auto_grad_meta_data()) {
    MS_EXCEPTION(RuntimeError) << "A tensor and its gradient cannot share autograd metadata.";
  }
  // Preserve the Python wrapper and its sharding metadata on a separate gradient tensor.
  leaf_tensor->set_grad(
    pynative::EnsureSourcePyObjForMsDispatch(grad_tensor, py::reinterpret_borrow<py::object>(value)));
  return 0;
  HANDLE_MS_EXCEPTION_RET_FAIL_END
}

extern PyObject *TensorPython_get_requires_grad(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (obj->value.has_side_effect()) {
    runtime::Pipeline::Get().WaitFrontend();
  }
  bool requires_grad = obj->value.GetTensor()->requires_grad();
  return PyBool_FromLong(requires_grad);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_is_leaf(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (obj->value.has_side_effect()) {
    runtime::Pipeline::Get().WaitFrontend();
  }
  bool is_leaf = obj->value.GetTensor()->is_leaf();
  return PyBool_FromLong(is_leaf);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_is_view_of_leaf(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (obj->value.has_side_effect()) {
    runtime::Pipeline::Get().WaitFrontend();
  }
  auto tensor = obj->value.GetTensor();
  bool is_view_of_leaf = false;
  auto view_meta = pynative::autograd::impl::GetViewAutogradMetaImpl(tensor);
  if (view_meta != nullptr) {
    const auto &base_tensor = view_meta->view_info().base();
    if (base_tensor != nullptr && pynative::AutoGradUtil::NeedGrad(base_tensor)) {
      auto auto_grad_meta_data = pynative::autograd::impl::GetAutogradMetaImpl(base_tensor);
      if (auto_grad_meta_data != nullptr) {
        auto grad_node = auto_grad_meta_data->UnsafeGetGradNodeImpl();
        is_view_of_leaf = grad_node != nullptr && grad_node->IsLeaf();
      }
    }
  }
  return PyBool_FromLong(is_view_of_leaf);
  HANDLE_MS_EXCEPTION_END
}

extern int TensorPython_set_requires_grad(PyObject *self, PyObject *value, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (obj->value.has_side_effect()) {
    runtime::Pipeline::Get().WaitFrontend();
  }
  if (!PyBool_Check(value)) {
    PyErr_SetString(PyExc_TypeError, "The requires_grad property value must be a boolean.");
  }
  obj->value.GetTensor()->set_requires_grad(PyObject_IsTrue(value) == 1);
  return 0;
  HANDLE_MS_EXCEPTION_RET_FAIL_END
}

extern PyObject *TensorPython_retains_grad(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (obj->value.has_side_effect()) {
    runtime::Pipeline::Get().WaitFrontend();
  }
  bool retains_grad = obj->value.GetTensor()->retains_grad();
  return PyBool_FromLong(retains_grad);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_grad_node(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (obj->value.has_side_effect()) {
    runtime::Pipeline::Get().WaitFrontend();
  }
  auto grad_node = obj->value.GetTensor()->grad_node();
  return pynative::autograd::Wrap(grad_node);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_version(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (obj->value.has_side_effect()) {
    runtime::Pipeline::Get().WaitFrontend();
  }
  const auto &tensor = obj->value.GetTensor();
  // Component aliases share a version counter; an inplace task may target their parent.
  if (tensor->need_pipeline_sync()) runtime::Pipeline::Get().WaitFrontend();
  runtime::Pipeline::Get().WaitBpropStage();
  const auto version = tensor->version().current_version();
  return PyLong_FromSize_t(version);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_output_index(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (obj->value.has_side_effect()) {
    runtime::Pipeline::Get().WaitFrontend();
  }
  const auto &tensor = obj->value.GetTensor();
  return PyLong_FromSize_t(tensor->output_index());
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_data(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  auto tensor = obj->value.GetTensor();
  if (tensor->has_ms_dispatch()) {
    // Only the Python subclass knows how to reconstruct its layout. Packing a
    // shallow C++ copy requires a source Python object that it does not own.
    auto detached = py::reinterpret_borrow<py::object>(self).attr("detach")();
    if (Py_TYPE(detached.ptr()) != Py_TYPE(self)) {
      MS_EXCEPTION(TypeError) << "Tensor.data requires detach() to preserve the dispatch subclass.";
    }
    auto data = reinterpret_cast<PyType<TensorPy> *>(detached.ptr())->value.GetTensor();
    if (data == tensor) {
      MS_EXCEPTION(RuntimeError) << "Tensor.data requires detach() to return a distinct tensor.";
    }
    data->set_version(Version());
    return detached.release().ptr();
  }
  auto new_tensor = std::make_shared<Tensor>(*tensor);
  new_tensor->set_auto_grad_meta_data(nullptr);
  new_tensor->set_version(Version());
  return PackTensor(new_tensor);
  HANDLE_MS_EXCEPTION_END
}

extern int TensorPython_set_data(PyObject *self, PyObject *other, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *self_obj = reinterpret_cast<PyType<TensorPy> *>(self);
  auto self_tensor = self_obj->value.GetTensor();

  PyType<TensorPy> *other_obj = reinterpret_cast<PyType<TensorPy> *>(other);
  auto other_tensor = other_obj->value.GetTensor();
  self_tensor->shallow_copy_from(*other_tensor);
  UpdateBackwardNodeMetaData(self_tensor);
  // Invalidate cached storage so untyped_storage() reflects the new data.
  self_obj->value.SetStorage(py::none());
  return 0;
  HANDLE_MS_EXCEPTION_RET_FAIL_END
}

extern PyObject *TensorPy_update_data(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyObject *other;
  if (!PyArg_ParseTuple(args, "O", &other)) {
    return nullptr;
  }

  if (!PyObject_TypeCheck(other, TensorPyType)) {
    auto *other_type = Py_TYPE(other);
    MS_EXCEPTION_IF_NULL(other_type);
    auto other_type_name = other_type->tp_name != nullptr ? other_type->tp_name : "<unknown>";
    MS_LOG(EXCEPTION) << "Only support input type Tensor, but got " << other_type_name;
  }

  PyType<TensorPy> *self_tensor = (PyType<TensorPy> *)self;
  PyType<TensorPy> *other_tensor = (PyType<TensorPy> *)(other);
  self_tensor->value.GetTensor()->shallow_copy_from(*other_tensor->value.GetTensor());
  // Invalidate cached storage so untyped_storage() reflects the new data.
  self_tensor->value.SetStorage(py::none());

  Py_INCREF(self);
  return self;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_is_meta(PyObject *self, void *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = reinterpret_cast<PyType<TensorPy> *>(self);
  TensorPy &tensor_py = tensor->value;
  if (TensorPybind::IsMeta(tensor_py)) {
    Py_RETURN_TRUE;
  }
  Py_RETURN_FALSE;
  HANDLE_MS_EXCEPTION_END
}

static PyObject *TensorPython_get_SubclassConstructed(PyObject *self, void *) {
  return PyBool_FromLong(reinterpret_cast<PyType<TensorPy> *>(self)->value.IsSubclassConstructed());
}

static PyGetSetDef PyTensorPython_getseters[] = {
  {"param_info", (getter)TensorPython_get_paramInfo, (setter)TensorPython_set_paramInfo, "paramInfo of the tensor",
   nullptr},
  {"init_finished", (getter)TensorPython_get_InitFinish, nullptr,
   "Indicates whether the Tensor initialization is finished.", NULL},
  {"_subclass_constructed", (getter)TensorPython_get_SubclassConstructed, nullptr,
   "Whether this wrapper was initialized by _make_subclass.", nullptr},
  {"const_arg", (getter)TensorPython_get_ConstArg, (setter)TensorPython_set_ConstArg,
   "Whether the tensor is a constant when it is used for the argument of a network.", NULL},
  {"init", (getter)TensorPython_get_init, (setter)TensorPython_set_init, "The information of init data.", NULL},
  {"device", (getter)TensorPython_get_device, nullptr, "This parameter is reserved and does not need to be configured.",
   NULL},
  {"is_meta", (getter)TensorPython_is_meta, nullptr, R"mydelimiter(
                                Check whether the tensor is on meta device.

                                Returns:
                                    Bool. If the tensor is on meta device, return ``True``. Otherwise, return ``False``.

                                Examples:
                                    >>> data = mindspore.Tensor(np.ones((2, 1), np.int32), device='meta')
                                    >>> data.is_meta
                                    True
                                )mydelimiter",
   NULL},
  {"parent_tensor_", (getter)TensorPython_get_ParentTensor, (setter)TensorPython_set_ParentTensor,
   "If current Tensor is an index value of another Tensor, set to another Tensor.", NULL},
  {"index_of_parent_", (getter)TensorPython_get_IndexOfParent, (setter)TensorPython_set_IndexOfParent,
   "index_of_parent_ will set to the index.", NULL},
  {"init_flag", (getter)TensorPython_get_init_flag, (setter)TensorPython_set_init_flag, "Get the initialization flag",
   NULL},
  {"_dtype", (getter)TensorPython_get_dtype, (setter)TensorPython_set_dtypeObj, R"mydelimiter(
                                Get the tensor's data type.

                                Returns:
                                    type, the data type of tensor.

                                Examples:
                                    >>> data = mindspore.Tensor(np.ones((2, 1), np.int32))
                                    >>> data.dtype
                                    Int32
                                )mydelimiter",
   NULL},
  {"dtype", (getter)TensorPython_get_dtype, nullptr, "Get the MetaTensor's dtype.", NULL},
  {"_shape", (getter)TensorPython_get_shape, (setter)TensorPython_set_shape, "Shape of the tensor", NULL},
  {"shape", (getter)TensorPython_getShape, nullptr, "Get the MetaTensor's shape.", NULL},
  {"_size", (getter)TensorPython_get_size, nullptr, R"mydelimiter(
                                Get tensor's data size.

                                Returns:
                                    size_t, the size of tensor.

                                Examples:
                                    >>> data = mindspore.Tensor(np.ones((2, 3)))
                                    >>> data.size
                                    6
                                )mydelimiter",
   nullptr},
  {"_itemsize", (getter)TensorPython_get_itemsize, nullptr, R"mydelimiter(
                                Get the tensor's length of one element in bytes.

                                Returns:
                                    itemsize, length of one element in bytes.

                                Examples:
                                    >>> data = mindspore.Tensor(np.ones((2, 1), np.int32))
                                    >>> data.itemsize
                                    4
                                )mydelimiter",
   nullptr},
  {"_nbytes", (getter)TensorPython_get_nbytes, nullptr, R"mydelimiter(
                                Get the tensor's total number of bytes.

                                Returns:
                                    nbytes, total number of bytes taken by the tensor.

                                Examples:
                                    >>> data = mindspore.Tensor(np.ones((2, 1), np.int32))
                                    >>> data.nbytes
                                    4
                                )mydelimiter",
   nullptr},
  {"_strides", (getter)TensorPython_get_strides, nullptr, R"mydelimiter(
                                Get the tensor's tuple of bytes to step in each dimension
                                when traversing an array.

                                Returns:
                                    tuple[int], the strides of the tensor.

                                Examples:
                                    >>> data = mindspore.Tensor(np.ones((2, 1), np.int32))
                                    >>> data.strides
                                    (4, 4)
                                )mydelimiter",
   nullptr},
  {"virtual_flag", (getter)TensorPython_get_Virtual, (setter)TensorPython_set_VirtualFlag, "Get the _virtual flag.",
   NULL},
  {"symbolic_shape", (getter)TensorPython_get_SymbolicShape, nullptr, "Get the symbolic shape.", NULL},
  {"_grad", (getter)TensorPython_get_grad, TensorPython_set_grad, "Get the _grad.", NULL},
  {"_requires_grad", (getter)TensorPython_get_requires_grad, (setter)TensorPython_set_requires_grad,
   "Get the requires_grad.", nullptr},
  {"_is_leaf", (getter)TensorPython_get_is_leaf, nullptr, "Get is leaf.", nullptr},
  {"_is_view_of_leaf", (getter)TensorPython_get_is_view_of_leaf, nullptr, "Get whether the tensor is a view of a leaf.",
   nullptr},
  {"_retains_grad", (getter)TensorPython_retains_grad, nullptr, "Get the retains_grad.", NULL},
  {"_grad_node", (getter)TensorPython_grad_node, nullptr, "Get the backward node.", NULL},
  {"_version", (getter)TensorPython_get_version, nullptr, "Get tensor's version.", NULL},
  {"_output_index", (getter)TensorPython_get_output_index, nullptr, "Get tensor's output index."},
  {"data", (getter)TensorPython_get_data, TensorPython_set_data, R"mydelimiter(
                                Get access to the raw data without tracking its computational history for autograd.

                                .. warning::
                                    This is an experimental API that is subject to change or deletion.

                                Returns:
                                    Tensor, a new tensor that shares the data storage with the original tensor.

                                Examples:
                                    >>> import mindspore as ms
                                    >>> tensor = ms.Tensor([1, 2, 3, 4])
                                    >>> print(tensor.data)
                                    [1 2 3 4]
                                )mydelimiter",
   NULL},
  {NULL}  // Sentinel
};

PyObject *TensorPy_pynew(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  PyType<TensorPy> *self;

  // alloc memory
  self = (PyType<TensorPy> *)type->tp_alloc(type, 0);
  return reinterpret_cast<PyObject *>(self);
}

/**
 * @brief Initialize Tensor Python object
 * @param obj Python object to initialize
 * @param args Positional arguments from Python
 * @param kwargs Keyword arguments from Python
 * @return 0 on success, -1 on failure
 *
 * This function handles the initialization of Tensor objects from Python,
 * parsing input arguments and setting up the tensor data structure.
 */
extern int TensorPy_pyinit(PyObject *obj, PyObject *args, PyObject *kwargs) {
  PyType<TensorPy> *self = reinterpret_cast<PyType<TensorPy> *>(obj);
  // parameter need to stop
  if (self->value.IsInitFinished()) {
    return 0;
  }
  struct TensorInitialization {
    PyObject *input_data_;
    PyObject *dtype_;
    PyObject *shape_;
    PyObject *init_;
    PyObject *const_arg_;
    PyObject *device_;
  };
  static const char *kws[] = {"input_data", "dtype", "shape", "init", "const_arg", "device", nullptr};
  constexpr const char fmt[] = "|OOOOOO:Tensor";
  TensorInitialization argsT = {Py_None, Py_None, Py_None, Py_None, Py_False, Py_None};
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, fmt, const_cast<char **>(kws), &argsT.input_data_, &argsT.dtype_,
                                   &argsT.shape_, &argsT.init_, &argsT.const_arg_, &argsT.device_)) {
    return -1;
  }
  py::dict p;
  HANDLE_MS_EXCEPTION
  p = GetPythonTensor().attr("_init")(
    py::cast<py::object>(py::handle(argsT.input_data_)), py::cast<py::object>(py::handle(argsT.dtype_)),
    py::cast<py::object>(py::handle(argsT.shape_)), py::cast<py::object>(py::handle(argsT.init_)),
    py::cast<py::object>(py::handle(argsT.const_arg_)), py::cast<py::object>(py::handle(argsT.device_)));
  if (MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET) == kMetaDevice &&
      (!p.contains("device") || py::isinstance<py::none>(p["device"]))) {
    p["device"] = "meta";
  }
  TensorPtr tensor = TensorPyImpl::InitTensor(p);
  new (&self->value) TensorPy(tensor);
  self->value.SetInitializer(TensorPyImpl::GetInitializerFromPython(p));
  self->value.SetConstArg(TensorPyImpl::GetConstArgFromPython(p));
  self->value.SetDevice(TensorPyImpl::GetDeviceFromPython(p));
  self->value.SetSymbolicShape(TensorPyImpl::GetSymbolicShapeFromPython(p));
  self->value.SetInitFinished(true);

  return 0;
  HANDLE_MS_EXCEPTION_RET_FAIL_END
}

PyObject *TensorPy_init_subclass_grad(PyObject *self, PyObject *require_grad) {
  HANDLE_MS_EXCEPTION
  if (!PyBool_Check(require_grad)) {
    PyErr_SetString(PyExc_TypeError, "requires_grad must be a bool");
    return nullptr;
  }
  auto obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (!obj->value.IsSubclassConstructed()) {
    PyErr_SetString(PyExc_RuntimeError, "Only native-created subclasses support this initializer");
    return nullptr;
  }
  if (obj->value.has_side_effect()) {
    runtime::Pipeline::Get().WaitFrontend();
  }
  // Explicit initialization creates a leaf without changing the shared source metadata.
  auto tensor = std::make_shared<Tensor>(*obj->value.GetTensor());
  tensor->set_auto_grad_meta_data(nullptr);
  tensor->clear_param_info();
  tensor->set_requires_grad(require_grad == Py_True);
  obj->value.SetTensor(tensor);
  Py_RETURN_NONE;
  HANDLE_MS_EXCEPTION_END
}

PyObject *TensorPy_make_subclass(PyTypeObject *, PyObject *args, PyObject *kwargs) {
  HANDLE_MS_EXCEPTION
  PyObject *cls_obj = nullptr;
  PyObject *local_tensor_obj = nullptr;
  PyObject *require_grad = nullptr;
  static const char *kws[] = {"cls", "data", "require_grad", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|O:_make_subclass", const_cast<char **>(kws), &cls_obj,
                                   &local_tensor_obj, &require_grad)) {
    return nullptr;
  }
  if (!PyType_Check(cls_obj) || !PyType_IsSubtype(reinterpret_cast<PyTypeObject *>(cls_obj), TensorPyType)) {
    PyErr_SetString(PyExc_TypeError, "cls must be a Tensor subclass");
    return nullptr;
  }
  if (require_grad != nullptr && !PyBool_Check(require_grad)) {
    PyErr_SetString(PyExc_TypeError, "require_grad must be a bool");
    return nullptr;
  }
  if (!tensor::IsPyObjectTensorPy(local_tensor_obj)) {
    PyErr_SetString(PyExc_TypeError, "local_tensor must be a Tensor");
    return nullptr;
  }

  auto local_tensor = ConvertPyObjectToTensor(local_tensor_obj);
  MS_EXCEPTION_IF_NULL(local_tensor);
  // Preserve the historical two-argument dispatch wrapper contract.
  if (require_grad == nullptr && local_tensor->auto_grad_meta_data() == nullptr) {
    local_tensor->set_auto_grad_meta_data(std::make_shared<pynative::autograd::AutoGradMetaData>());
  }
  auto new_tensor = std::make_shared<Tensor>(*local_tensor);
  if (require_grad != nullptr) {
    // Share storage/version, but give the explicit leaf its own autograd and parameter metadata.
    new_tensor->set_auto_grad_meta_data(nullptr);
    new_tensor->clear_param_info();
    new_tensor->set_requires_grad(require_grad == Py_True);
  }

  auto ms_dispatch_attr = FastGetPyObjectAttr(cls_obj, pynative::GetMsDispatchStr().c_str());
  if (ms_dispatch_attr.ptr() != nullptr) {
    MS_LOG(DEBUG) << "Set ms_dispatch flag to " << new_tensor->ToString();
    new_tensor->set_has_ms_dispatch(true);
    TensorPybind::SetUserData(new_tensor, py::str(pynative::GetMsDispatchStr()), ms_dispatch_attr);
    // NOTE: Do NOT also stash source_py_obj on ``new_tensor`` here.
    // ``new_tensor`` is held by ``obj->value`` (shared_ptr), so a
    // source_py_obj user_data carrying ``obj`` would form a refcount
    // cycle: Python obj -> C++ tensor -> Python obj.  source_py_obj is
    // populated only on separate shadow tensors at Python/C++ return
    // boundaries where the lifetime is short and the cycle resolves naturally.
  }
  auto type = reinterpret_cast<PyTypeObject *>(cls_obj);
  PyObject *obj = type->tp_alloc(type, 0);
  if (obj == nullptr) {
    return nullptr;
  }
  auto v = reinterpret_cast<PyType<TensorPy> *>(obj);
  new (&v->value) TensorPy(new_tensor);
  v->value.SetInitFinished(true);
  v->value.SetSubclassConstructed();
  return obj;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_set_paramInfo_(PyObject *, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyObject *self;
  PyObject *value;
  if (!PyArg_ParseTuple(args, "OO", &self, &value)) {
    return nullptr;
  }
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  ParamInfoPtr paramInfo_object = py::cast<ParamInfoPtr>(value);
  obj->value.SetParamInfo(paramInfo_object);
  Py_RETURN_NONE;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_asnumpy(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *py_tensor;
  pybind11::array np_array;
  if (self == NULL) {
    PyObject *oriTensor;
    if (!PyArg_ParseTuple(args, "O", &oriTensor)) {
      return nullptr;
    }
    py_tensor = (PyType<TensorPy> *)oriTensor;
  } else {
    py_tensor = (PyType<TensorPy> *)self;
  }
  TensorPy &tensorPy = py_tensor->value;
  auto tensor = tensorPy.GetTensor();
  np_array = TensorPybind::SyncAsNumpy(*tensor);
  return np_array.release().ptr();  // usr ptr() to get PyObject*
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_numpy_non_blocking(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *py_tensor;
  pybind11::array np_array;
  if (self == NULL) {
    PyObject *oriTensor;
    if (!PyArg_ParseTuple(args, "O", &oriTensor)) {
      return nullptr;
    }
    py_tensor = (PyType<TensorPy> *)oriTensor;
  } else {
    py_tensor = (PyType<TensorPy> *)self;
  }
  TensorPy &tensorPy = py_tensor->value;
  auto tensor = tensorPy.GetTensor();
  runtime::Pipeline::Get().WaitBackend();
  np_array = tensor::NumpyNonBlocking(*tensor);
  return np_array.release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_data_sync(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  runtime::Pipeline::Get().WaitAll();
  MS_LOG(WARNING) << "Calling deprecate API: Tensor::data_sync.";
  Py_RETURN_NONE;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_repr(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *py_tensor = (PyType<TensorPy> *)self;
  const auto &tensor = py_tensor->value.GetTensor();
  MS_EXCEPTION_IF_NULL(tensor);
  const auto &device_address = tensor->device_address();
  std::string repr = (device_address != nullptr && device_address->GetDeviceType() == device::DeviceType::kMeta)
                       ? tensor->ToStringRepr()
                       : tensor->cpu()->ToStringRepr();
  return PyUnicode_FromString(repr.c_str());
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_from_numpy(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyObject *numpy_array;
  if (!PyArg_ParseTuple(args, "O", &numpy_array)) {
    return nullptr;
  }
  if (!py::isinstance<py::array>(numpy_array)) {
    PyErr_SetString(PyExc_TypeError, "Expected a NumPy array.");
    return nullptr;
  }
  py::array input = py::cast<py::array>(numpy_array);
  return tensor::PackTensor(tensor::MakeTensorOfNumpy(input));
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_pin_memory(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = reinterpret_cast<PyType<TensorPy> *>(self);
  TensorPy &value = tensor->value;
  if (TensorPybind::IsPinned(value)) {
    Py_INCREF(self);
    return self;
  }
  runtime::Pipeline::Get().WaitForward();
  return tensor::PackTensor(TensorPybind::MakePinMemoryTensor(value));
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_is_pinned(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = reinterpret_cast<PyType<TensorPy> *>(self);
  TensorPy &tensor_py = tensor->value;
  if (TensorPybind::IsPinned(tensor_py)) {
    Py_RETURN_TRUE;
  }
  Py_RETURN_FALSE;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_is_shared(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = reinterpret_cast<PyType<TensorPy> *>(self);
  TensorPy &tensor_py = tensor->value;
  if (TensorPybind::IsShared(tensor_py)) {
    Py_RETURN_TRUE;
  }
  Py_RETURN_FALSE;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorIndex_setitem_index_info(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyObject *py_data;
  PyObject *py_index;
  PyObject *py_value;
  int is_ascend = 1;
  if (!PyArg_ParseTuple(args, "OOO|i", &py_data, &py_index, &py_value, &is_ascend)) {
    return nullptr;
  }
  pybind11::object data = pybind11::reinterpret_borrow<pybind11::object>(py_data);
  pybind11::object index = pybind11::reinterpret_borrow<pybind11::object>(py_index);
  pybind11::object value = pybind11::reinterpret_borrow<pybind11::object>(py_value);
  pybind11::bool_ ascend = static_cast<bool>(is_ascend);
  py::object result = TensorIndex::SetItemIndexInfo(data, index, value, ascend);
  return result.release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorIndex_getitem_index_info(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyObject *py_data;
  PyObject *py_index;
  int is_ascend = 1;
  if (!PyArg_ParseTuple(args, "OO|i", &py_data, &py_index, &is_ascend)) {
    return nullptr;
  }
  py::object data = py::reinterpret_borrow<py::object>(py_data);
  py::object index = py::reinterpret_borrow<py::object>(py_index);
  py::bool_ ascend = static_cast<bool>(is_ascend);
  py::object result;

  result = TensorIndex::GetItemIndexInfo(data, index, ascend);
  if (result.is_none()) {
    Py_INCREF(Py_None);
    return Py_None;
  }

  return result.release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_check_stub(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  bool result = Tensor::CheckStub();
  return PyBool_FromLong(result);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_bytes(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  auto tensor = obj->value.GetTensor();
  py::bytes bytes = TensorPybind::GetBytes(*tensor);
  return bytes.release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPy_convert_bytes_to_tensor(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyObject *bytes_obj;     // py::bytes object
  PyObject *dims_obj;      // py::tuple object
  PyObject *type_ptr_obj;  // TypePtr object
  if (!PyArg_ParseTuple(args, "OOO", &bytes_obj, &dims_obj, &type_ptr_obj)) {
    return nullptr;
  }
  py::bytes bytes = py::reinterpret_borrow<py::bytes>(bytes_obj);
  py::tuple dims = py::reinterpret_borrow<py::tuple>(dims_obj);
  TypePtr type_ptr = py::cast<TypePtr>(py::handle(type_ptr_obj));
  TensorPyPtr tensor = TensorPyImpl::ConvertBytesToTensor(bytes, dims, type_ptr);
  PyType<TensorPy> *py_tensor = (PyType<TensorPy> *)TensorPyType->tp_alloc(TensorPyType, 0);
  if (py_tensor == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "Failed to create TensorPy object");
    return nullptr;
  }
  new (&py_tensor->value) TensorPy(tensor->GetTensor());
  py_tensor->value.SetInitFinished(true);
  return reinterpret_cast<PyObject *>(py_tensor);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_flush_from_cache(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  auto tensor = obj->value.GetTensor();
  TensorPybind::FlushFromCache(*tensor);
  Py_RETURN_NONE;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_is_init(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = reinterpret_cast<PyType<TensorPy> *>(self);
  bool result = tensor->value.IsInit();
  return PyBool_FromLong(result);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_set_initFlag(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = reinterpret_cast<PyType<TensorPy> *>(self);
  int flag;
  if (!PyArg_ParseTuple(args, "i", &flag)) {
    return nullptr;
  }
  tensor->value.SetInitFlag(static_cast<bool>(flag));
  Py_RETURN_NONE;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_data_dim(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = reinterpret_cast<PyType<TensorPy> *>(self);
  int dim = tensor->value.DataDim();
  return PyLong_FromLong(dim);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_assign_value(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyObject *py_tensor;
  if (!PyArg_ParseTuple(args, "O", &py_tensor)) {
    return nullptr;
  }
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  if (PyObject_TypeCheck(py_tensor, TensorPyType)) {
    PyType<TensorPy> *tensorpy = (PyType<TensorPy> *)(py_tensor);
    tensor->value.AssignValue(tensorpy->value);
  } else if (py::isinstance<mindspore::tensor::Tensor>(py_tensor) || py::isinstance<Tensor>(py_tensor)) {
    Tensor *tensor_data = reinterpret_cast<Tensor *>(py_tensor);
    tensor->value.GetTensor()->AssignValue(*tensor_data);
  } else {
    PyType<TensorPy> *tensorpy = (PyType<TensorPy> *)(py_tensor);
    tensor->value.AssignValue(tensorpy->value);
  }
  // Invalidate cached storage so untyped_storage() reflects the new data.
  tensor->value.SetStorage(py::none());
  Py_INCREF(self);
  return self;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_set_dtype(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyObject *py_type;

  if (!PyArg_ParseTuple(args, "O", &py_type)) {
    return nullptr;
  }
  TypePtr type_ptr = py::cast<TypePtr>(py::handle(py_type));
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  runtime::Pipeline::Get().WaitForward();
  TypePtr result = tensor->value.SetDtype(type_ptr);

  return py::cast(result).release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_offload(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  const char *file_path;
  if (!PyArg_ParseTuple(args, "s", &file_path)) {
    return nullptr;
  }
  runtime::Pipeline::Get().WaitForward();
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  bool success = tensor->value.Offload(file_path);
  return PyBool_FromLong(success);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_offload_file_path(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  const std::string &file_path = tensor->value.GetOffloadFilePath();
  return PyUnicode_FromString(file_path.c_str());
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_move_to(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  const char *to;
  int blocking;
  if (!PyArg_ParseTuple(args, "si", &to, &blocking)) {
    return nullptr;
  }
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  auto tensorTmp = tensor->value.GetTensor();
  return tensor::PackTensor(TensorPybind::MoveTo(*tensorTmp, std::string(to), blocking));
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPy_set_user_data(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  const char *key;
  PyObject *value_obj;
  if (!PyArg_ParseTuple(args, "sO", &key, &value_obj)) {
    return nullptr;
  }
  if (pynative::IsSourcePyObjKey(key)) {
    MS_LOG(EXCEPTION) << "The tensor user data key '" << key << "' is reserved for internal ms_dispatch state.";
  }
  TensorPybind::SetUserData(tensor->value.GetTensor(), py::str(key), py::reinterpret_borrow<py::object>(value_obj));
  Py_RETURN_NONE;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPy_get_user_data(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  const char *key;
  if (!PyArg_ParseTuple(args, "s", &key)) {
    return nullptr;
  }
  py::object result = TensorPybind::GetUserData(tensor->value.GetTensor(), py::str(key));
  return result.release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_set_cast_dtype(PyObject *self, PyObject *args, PyObject *kwargs) {
  HANDLE_MS_EXCEPTION
  PyObject *dtype_obj = nullptr;
  if (!PyArg_ParseTuple(args, "|O", &dtype_obj)) {
    return nullptr;
  }
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  TypePtr dtype = nullptr;
  if (dtype_obj != nullptr) {
    dtype = py::cast<TypePtr>(py::handle(dtype_obj));
  }
  tensor->value.SetCastDtype(dtype);
  Py_RETURN_NONE;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_execute_lazy_task(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = reinterpret_cast<PyType<TensorPy> *>(self);
  tensor->value.ExecuteLazyTask();
  Py_RETURN_NONE;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_is_contiguous(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  bool result = tensor->value.IsContiguous();
  return PyBool_FromLong(result);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_is_complex(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  bool result = tensor->value.IsComplex();
  return PyBool_FromLong(result);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_is_signed(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  bool result = tensor->value.IsSigned();
  return PyBool_FromLong(result);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_stride(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  std::vector<int64_t> stride = tensor->value.GetStride();
  PyObject *py_stride = PyList_New(stride.size());
  for (size_t i = 0; i < stride.size(); ++i) {
    PyList_SetItem(py_stride, i, PyLong_FromLongLong(stride[i]));
  }

  return py_stride;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_get_storage_offset(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  int64_t offset = tensor->value.GetStorageOffset();
  return PyLong_FromLongLong(offset);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *RegisterTensorBackwardHook(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyObject *tensor_obj;
  PyObject *hook_func;
  if (!PyArg_ParseTuple(args, "OO", &tensor_obj, &hook_func)) {
    return nullptr;
  }
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)tensor_obj;
  py::function hook = py::cast<py::function>(hook_func);
  uint64_t hook_id = pynative::HookAdapter::RegisterTensorBackwardHook(tensor->value.GetTensor(), hook);
  return PyLong_FromUnsignedLongLong(hook_id);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *RemoveTensorBackwardHook(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  uint64_t handle_id;
  if (!PyArg_ParseTuple(args, "K", &handle_id)) {
    return nullptr;
  }
  pynative::HookAdapter::RemoveTensorBackwardHook(handle_id);
  Py_RETURN_NONE;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_ToString(PyObject *self, PyObject *) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  std::string result = tensor->value.ToString();
  return PyUnicode_FromString(result.c_str());
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_SetOffload(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyObject *tensor_obj;
  PyObject *releaseObj;
  if (!PyArg_ParseTuple(args, "OO", &tensor_obj, &releaseObj)) {
    return nullptr;
  }
  runtime::Pipeline::Get().WaitForward();
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)tensor_obj;
  bool release = (PyObject_IsTrue(releaseObj) == 1);
  auto tensorTmp = tensor->value.GetTensor();
  TensorPybind::Offload(tensorTmp, release);
  Py_RETURN_NONE;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_set_device_address(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  uintptr_t addr;
  ShapeVector shape;
  PyObject *shape_obj;
  PyObject *type_ptr_obj;

  if (!PyArg_ParseTuple(args, "KOO", &addr, &shape_obj, &type_ptr_obj)) {
    return nullptr;
  }
  if (PyTuple_Check(shape_obj)) {
    for (Py_ssize_t i = 0; i < PyTuple_Size(shape_obj); ++i) {
      PyObject *item = PyTuple_GET_ITEM(shape_obj, i);
      shape.push_back(PyLong_AsLong(item));
    }
  } else if (PyList_Check(shape_obj)) {
    for (Py_ssize_t i = 0; i < PyList_Size(shape_obj); ++i) {
      PyObject *item = PyList_GetItem(shape_obj, i);
      shape.push_back(PyLong_AsLong(item));
    }
  } else {
    return nullptr;
  }
  TypePtr type_ptr = py::cast<TypePtr>(py::handle(type_ptr_obj));
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  auto tensorTmp = tensor->value.GetTensor();
  runtime::Pipeline::Get().WaitForward();
  TensorPybind::SetDeviceAddress(tensorTmp, addr, shape, type_ptr);

  Py_RETURN_NONE;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_GetItem(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION

  PyObject *py_index = NULL;
  if (!PyArg_ParseTuple(args, "O", &py_index)) {
    return nullptr;
  }
  const auto device_type = DeviceManagerConf::GetInstance()->device_type();
  if (device_type == device::DeviceType::kAscend && !trace::IsTracing() && !Tensor::CheckStub()) {
    return TensorIndex::TensorGetItem(self, py::reinterpret_borrow<py::object>(py_index));
  }
  py::object self_obj = py::reinterpret_borrow<py::object>(self);
  py::object py_index_obj = py::reinterpret_borrow<py::object>(py_index);
  py::object py_result_obj = self_obj.attr("_getitem_origin")(py_index_obj);
  trace::CaptureResolveOperation(py::make_tuple(self_obj, py_index_obj), "getitem", &py_result_obj);
  return py_result_obj.release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_SetItem(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyObject *py_index = NULL, *py_value = NULL;
  if (!PyArg_ParseTuple(args, "|OO", &py_index, &py_value)) {
    return nullptr;
  }
  const auto device_type = DeviceManagerConf::GetInstance()->device_type();
  if (device_type == device::DeviceType::kAscend && !trace::IsTracing() && !Tensor::CheckStub()) {
    return TensorIndex::TensorSetItem(self, py::reinterpret_borrow<py::object>(py_index),
                                      py::reinterpret_borrow<py::object>(py_value));
  }
  py::object self_obj = py::reinterpret_borrow<py::object>(self);
  py::object py_index_obj = py::reinterpret_borrow<py::object>(py_index);
  py::object py_value_obj = py::reinterpret_borrow<py::object>(py_value);
  py::object py_result_obj = self_obj.attr("_setitem_origin")(py_index_obj, py_value_obj);
  trace::CaptureResolveOperation(py::make_tuple(self_obj, py_index_obj, py_value_obj), "setitem", &py_result_obj);
  if (py_result_obj.is(py::none())) {
    return nullptr;
  }
  return py_result_obj.release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_GetNewItem(PyObject *self, PyObject *args, PyObject *kwargs) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  auto tensorTmp = tensor->value.GetTensor();
  py::object result = TensorPybind::Item(tensorTmp);
  return result.release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_ToList(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  auto tensorTmp = tensor->value.GetTensor();
  py::object result = TensorPybind::ToList(tensorTmp);
  return result.release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_HasAutoGrad(PyObject *self, PyObject *args, PyObject *kwargs) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  bool result = tensor->value.HasAutoGrad();
  return PyBool_FromLong(result);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_GetHooks(PyObject *self, PyObject *args, PyObject *kwargs) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  auto tensorTmp = tensor->value.GetTensor();
  py::list result = pynative::HookAdapter::GetHooks(tensorTmp);
  return result.release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_Storage(PyObject *self, PyObject *args, PyObject *kwargs) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  if (tensor->value.GetStorage().is_none()) {
    auto tensorTmp = tensor->value.GetTensor();
    runtime::Pipeline::Get().WaitForward();
    MS_EXCEPTION_IF_NULL(tensorTmp);
    tensorTmp->set_need_pipeline_sync(true);
    auto device_sync = tensorTmp->device_address();
    device::DeviceAddressPtr device_address = nullptr;
    if (device_sync != nullptr) {
      device_address = std::dynamic_pointer_cast<device::DeviceAddress>(device_sync);
    } else {
      MS_LOG(EXCEPTION) << "Current Tensor has no device!";
    }
    auto result = std::make_shared<StorageBase>(device_address, tensorTmp->data_type());
    Storage storage = Storage(result);
    tensor->value.SetStorage(py::reinterpret_steal<py::object>(CreateStoragePyObj(storage)));
  }
  py::object storage_obj = tensor->value.GetStorage();
  return storage_obj.release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_GetDataPtr(PyObject *self, PyObject *args, PyObject *kwargs) {
  HANDLE_MS_EXCEPTION
  PyObject *tensor_obj;
  if (self != nullptr) {
    tensor_obj = self;
  } else if (!PyArg_ParseTuple(args, "O", &tensor_obj)) {
    return nullptr;
  }
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)tensor_obj;
  auto tensorTmp = tensor->value.GetTensor();
  uintptr_t dataPtr = TensorPybind::DataPtr(tensorTmp);
  PyObject *dataPtrResult = PyLong_FromVoidPtr(reinterpret_cast<void *>(dataPtr));
  return dataPtrResult;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_NeedContiguous(PyObject *self, PyObject *args, PyObject *kwargs) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  bool result = tensor->value.NeedContiguous();
  return PyBool_FromLong(result);
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_SetLoad(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyObject *obj;
  if (self != nullptr) {
    obj = self;
  } else if (!PyArg_ParseTuple(args, "O", &obj)) {
    return nullptr;
  }
  PyType<TensorPy> *tensorObj = (PyType<TensorPy> *)obj;
  auto tensor = tensorObj->value.GetTensor();
  TensorPybind::Load(*tensor);
  Py_RETURN_NONE;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_RequiresGrad(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  MS_EXCEPTION_IF_NULL(self);
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  bool requires_grad = true;
  if (!PyArg_ParseTuple(args, "|p", &requires_grad)) {
    return nullptr;
  }
  obj->value.GetTensor()->set_requires_grad(requires_grad);
  Py_RETURN_NONE;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_RetainGrad(PyObject *self, PyObject *) {
  HANDLE_MS_EXCEPTION
  MS_EXCEPTION_IF_NULL(self);
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (obj->value.has_side_effect()) {
    runtime::Pipeline::Get().WaitFrontend();
  }
  obj->value.GetTensor()->retain_grad();
  Py_RETURN_NONE;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_SetSharedMemory(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyType<TensorPy> *tensor = reinterpret_cast<PyType<TensorPy> *>(self);
  auto ret = TensorPybind::SharedMemory(tensor->value.GetTensor());
  if (!ret) {
    MS_LOG(WARNING) << "Failed to create shared memory between host and device";
  }
  Py_INCREF(self);
  return self;
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_getstate(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyObject *state;
  if (self != nullptr) {
    state = self;
  } else {
    if (!PyArg_ParseTuple(args, "O", &state)) {
      return nullptr;
    }
  }

  PyType<TensorPy> *tensor = (PyType<TensorPy> *)state;
  auto tensorTmp = tensor->value.GetTensor();
  if (tensorTmp->has_sparse_storage()) {
    std::vector<TensorPtr> buffers;
    if (tensorTmp->is_sparse()) {
      const auto &data = static_cast<const tensor::SparseCooTensorData &>(*tensorTmp->sparse_data());
      buffers = {data.indices(), data.values()};
    } else {
      const auto &data = static_cast<const tensor::SparseCompressedData &>(*tensorTmp->sparse_data());
      buffers = {data.compressed_indices(), data.plain_indices(), data.values()};
    }
    py::tuple components(buffers.size());
    size_t index = 0;
    for (const auto &component : buffers) {
      components[index++] = py::reinterpret_steal<py::object>(PackTensor(component));
    }
    auto result = py::make_tuple("unified_sparse_v1", static_cast<int>(tensorTmp->layout()), tensorTmp->shape(),
                                 tensorTmp->is_sparse() && tensorTmp->is_coalesced(), components);
    return result.release().ptr();
  }
  py::array numpy_array = TensorPybind::SyncAsNumpy(*tensorTmp);
  py::tuple result = py::make_tuple(numpy_array);
  return result.release().ptr();
  HANDLE_MS_EXCEPTION_END
}

extern PyObject *TensorPython_setstate(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyObject *state;
  PyObject *tensor;
  if (self != nullptr) {
    tensor = self;
    if (!PyArg_ParseTuple(args, "O", &state)) {
      return nullptr;
    }
  } else if (!PyArg_ParseTuple(args, "OO", &tensor, &state)) {
    return nullptr;
  }
  if (!PyTuple_Check(state)) {
    PyErr_SetString(PyExc_RuntimeError, "Invalid state!");
    return nullptr;
  }
  py::tuple t = py::reinterpret_borrow<py::tuple>(state);
  py::dict p;
  TensorPtr tensorPy;
  if (t.size() == 5 && py::isinstance<py::str>(t[0]) && t[0].cast<std::string>() == "unified_sparse_v1") {
    const auto layout = t[1].cast<int>();
    const auto shape = t[2].cast<ShapeVector>();
    const auto components = t[4].cast<py::tuple>();
    if ((layout != 1 && layout != 2) || components.size() != (layout == 1 ? 2 : 3)) {
      MS_EXCEPTION(ValueError) << "Invalid sparse Tensor pickle components.";
    }
    auto indices = ConvertToTensor(components[components.size() - 2]);
    auto values = ConvertToTensor(components[components.size() - 1]);
    std::shared_ptr<const tensor::SparseTensorData> data;
    if (layout == 1) {
      data = std::make_shared<tensor::SparseCooTensorData>(indices, values, shape, t[3].cast<bool>());
    } else {
      data = std::make_shared<tensor::SparseCompressedData>(tensor::TensorLayout::kSparseCsr,
                                                            ConvertToTensor(components[0]), indices, values, shape);
    }
    tensorPy = std::make_shared<tensor::Tensor>(shape, std::move(data));
    p["device"] = "CPU";
  } else if (t.size() == 1) {
    p["input_data"] = t[0].cast<py::array>();
    tensorPy = TensorPyImpl::InitTensor(p);
  } else {
    MS_EXCEPTION(ValueError) << "Invalid Tensor pickle state.";
  }
  PyType<TensorPy> *resultTensor = (PyType<TensorPy> *)tensor;
  if (resultTensor == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "Failed to create TensorPy object");
    return nullptr;
  }
  new (&resultTensor->value) TensorPy(tensorPy);
  resultTensor->value.SetInitializer(TensorPyImpl::GetInitializerFromPython(p));
  resultTensor->value.SetConstArg(TensorPyImpl::GetConstArgFromPython(p));
  resultTensor->value.SetDevice(TensorPyImpl::GetDeviceFromPython(p));
  resultTensor->value.SetSymbolicShape(TensorPyImpl::GetSymbolicShapeFromPython(p));
  resultTensor->value.SetInitFinished(true);
  Py_INCREF(resultTensor);
  return reinterpret_cast<PyObject *>(resultTensor);
  HANDLE_MS_EXCEPTION_END
}

static PyObject *TensorPython_FromDLPack(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  PyObject *tensor_obj = nullptr;
  if (!PyArg_ParseTuple(args, "O", &tensor_obj)) {
    return nullptr;
  }
  py::object dlpack_capsule = py::reinterpret_borrow<py::object>(tensor_obj);
  TensorPtr tensor = TensorPybind::FromDLPack(dlpack_capsule);
  return tensor::PackTensor(tensor);
  HANDLE_MS_EXCEPTION_END
}

static PyObject *TensorPython_ToDLPack(PyObject *self, PyObject *args) {
  HANDLE_MS_EXCEPTION
  py::object tensor_py = py::reinterpret_borrow<py::object>(self);
  py::object result = TensorPybind::ToDLPack(tensor_py);
  return result.release().ptr();
  HANDLE_MS_EXCEPTION_END
}
extern PyObject *TensorPython_Set(PyObject *self, PyObject *args, PyObject *kwargs) {
  HANDLE_MS_EXCEPTION
  static pynative::PythonArgParser parser(
    {
      "Set()",
      "Set(storage source)",
      "Set(storage source, int storage_offset, tuple[int]|list[int] size, tuple[int]|list[int] stride=None)",
      "Set(tensor source)",
      "Set(tensor source, int storage_offset, tuple[int]|list[int] size, tuple[int]|list[int] stride=None)",
    },
    "set_");
  auto parse_args = parser.Parse(args, kwargs, true);
  PyType<TensorPy> *py_tensor = reinterpret_cast<PyType<TensorPy> *>(self);
  TensorPy &tensor_py = py_tensor->value;
  return PackTensor(TensorSet_(tensor_py, parse_args));
  HANDLE_MS_EXCEPTION_END
}

static PyMethodDef Tensor_methods[] = {
  {"_init_subclass_grad", (PyCFunction)TensorPy_init_subclass_grad, METH_O,
   "Initialize independent subclass leaf gradient metadata"},
  {"_make_subclass", (PyCFunction)TensorPy_make_subclass, METH_STATIC | METH_VARARGS | METH_KEYWORDS,
   "Make subclass of Tensor"},
  {"_update_data", (PyCFunction)TensorPy_update_data, METH_VARARGS, "Update data of Tensor"},
  {"set_param_info", (PyCFunction)TensorPython_set_paramInfo_, METH_STATIC | METH_VARARGS, "set param info"},
  {"asnumpy", (PyCFunction)TensorPython_asnumpy, METH_VARARGS, R"mydelimiter(
                                Convert tensor to numpy.ndarray.

                                Returns:
                                    numpy.ndarray.

                                Examples:
                                    >>> data = mindspore.Tensor(np.ones((2, 3)))
                                    >>> array = data.asnumpy()
                                    >>> array
                                    array([[1., 1., 1.],
                                           [1., 1., 1.]])
                                )mydelimiter"},
  {"_numpy_non_blocking", (PyCFunction)TensorPython_numpy_non_blocking, METH_VARARGS, R"mydelimiter(
                                Convert the Tensor to a NumPy array using a non-blocking device-to-host copy.

                                WARNING
                                -------
                                This API is unsafe. The returned NumPy array may contain uninitialized
                                or partially-copied data if the caller reads it before the device transfer
                                actually finishes.

                                Users must explicitly synchronize the device/stream before reading or
                                using the resulting NumPy array.

                                Returns:
                                    numpy.ndarray.

                                Examples:
                                    >>> data = mindspore.Tensor(np.ones((2, 3))).to("Ascend")
                                    >>> data = data + 1
                                    >>> array = data.to("CPU", non_blocking=True)._numpy_non_blocking()
                                    >>> mindspore.runtime.synchronize()
                                    >>> array
                                    array([[2., 2., 2.],
                                          [2., 2., 2.]])
                                )mydelimiter"},
  {"data_sync", (PyCFunction)TensorPython_data_sync, METH_VARARGS, "Synchronize data with optional wait"},
  {"__repr__", (PyCFunction)TensorPython_repr, METH_NOARGS, "Return the string representation of the tensor."},
  {"from_numpy", TensorPython_from_numpy, METH_STATIC | METH_VARARGS, R"mydelimiter(
                                Creates a Tensor from a numpy.ndarray without copy.

                                Arg:
                                    array (numpy.ndarray): The input ndarray.

                                Returns:
                                    Tensor, tensor with shared data to input ndarray.

                                Examples:
                                    >>> a = np.ones((2, 3))
                                    >>> t = mindspore.Tensor.from_numpy(a)
                                )mydelimiter"},
  {"pin_memory", TensorPython_pin_memory, METH_VARARGS, R"mydelimiter(
                                Copy current Tensor to pinned memory, and return a new Tensor.

                                Returns:
                                    Tensor, with same elements as the input tensor.

                                Examples:
                                    >>> import mindspore as ms
                                    >>> from mindspore import Tensor
                                    >>> x = Tensor([1, 2, 3], ms.int16)
                                    >>> out = x.pin_memory()
                                    >>> print(out)
                                    [1 2 3]
                                )mydelimiter"},
  {"is_pinned", TensorPython_is_pinned, METH_NOARGS, R"mydelimiter(
                                Check whether a Tensor is allocated in pinned memory.

                                Returns:
                                    bool, whether the tensor is allocated in pinned memory.

                                Examples:
                                    >>> import mindspore as ms
                                    >>> from mindspore import Tensor
                                    >>> x = ms.Tensor([1, 2, 3], ms.int16)
                                    >>> print(x.is_pinned())
                                    False
                                )mydelimiter"},
  {"is_shared", TensorPython_is_shared, METH_NOARGS, R"mydelimiter(
                                Check whether a Tensor is in the shared memory.

                                Note:
                                    For Ascend tensor, ``True`` is always returned.

                                Returns:
                                    Bool. If the tensor is in the shared memory, return ``True``. Otherwise,
                                    return ``False``.

                                Examples:
                                    >>> import mindspore as ms
                                    >>> from mindspore import Tensor
                                    >>> x = ms.Tensor([1, 2, 3], ms.int16)
                                    >>> print(x.is_shared())
                                    False
                                )mydelimiter"},
  {"setitem_index_info", TensorIndex_setitem_index_info, METH_STATIC | METH_VARARGS, "Set item index information."},
  {"getitem_index_info", TensorIndex_getitem_index_info, METH_STATIC | METH_VARARGS, "Get item index information."},
  {"_is_test_stub", TensorPython_check_stub, METH_STATIC | METH_NOARGS, "Check if this is a test stub."},
  {"get_bytes", TensorPython_get_bytes, METH_VARARGS, R"mydelimiter(
                                Get raw data of tensor with type of bytes.

                                Returns:
                                    Bytes of tensor.

                                Examples:
                                    >>> import mindspore as ms
                                    >>> from mindspore import Tensor
                                    >>> x = ms.Tensor([1, 2, 3], ms.int16)
                                    >>> print(x.get_bytes())
                                    b'\x01\x00\x02\x00\x03\x00'
                                )mydelimiter"},
  {"convert_bytes_to_tensor", TensorPy_convert_bytes_to_tensor, METH_STATIC | METH_VARARGS,
   R"mydelimiter(
                                Convert raw data to tensor.

                                Returns:
                                    Tensor.

                                Examples:
                                    >>> import mindspore as ms
                                    >>> from mindspore import Tensor
                                    >>> x = Tensor([1, 2, 3], ms.int16)
                                    >>> out = Tensor.convert_bytes_to_tensor(x.get_bytes(), x.shape, x.dtype)
                                    >>> print(x.asnumpy())
                                    [1 2 3]
                                )mydelimiter"},
  {"_flush_from_cache", TensorPython_flush_from_cache, METH_NOARGS, R"mydelimiter(
                                Flush Cache data to Host if tensor is cache enable.

                                Returns:
                                    None.

                                Examples:
                                    >>> data = mindspore.Tensor(np.ones((2, 3)))
                                    >>> data._flush_from_cache()
                                )mydelimiter"},
  {"is_init", TensorPython_is_init, METH_NOARGS, R"mydelimiter(
                                Get tensor init_flag.

                                Returns:
                                    bool, whether the tensor init.

                                Examples:
                                    >>> data = mindspore.Tensor(np.ones((2, 3)))
                                    >>> data.is_init()
                                    False
                                )mydelimiter"},
  {"set_init_flag", TensorPython_set_initFlag, METH_VARARGS, R"mydelimiter(
                                Set tensor init_flag.

                                Examples:
                                    >>> data = mindspore.Tensor(np.ones((2, 3)))
                                    >>> data.set_init_flag(True)
                                )mydelimiter"},
  {"dim", TensorPython_data_dim, METH_VARARGS, R"mydelimiter(
                                Get tensor's data dimension.

                                Returns:
                                    int, the dimension of tensor.

                                Examples:
                                    >>> data = mindspore.Tensor(np.ones((2, 3)))
                                    >>> data.dim()
                                    2
                                )mydelimiter"},
  {"assign_value_cpp", TensorPython_assign_value, METH_VARARGS, R"mydelimiter(
                                Assign another tensor value to this.

                                Arg:
                                    value (:class:`mindspore.tensor`): The value tensor.

                                Examples:
                                    >>> data = mindspore.Tensor(np.ones((1, 2), np.float32))
                                    >>> data2 = mindspore.Tensor(np.ones((2, 2), np.float32))
                                    >>> data.assign_value(data2)
                                    >>> data.shape
                                    (2, 2)
                                )mydelimiter"},
  {"set_dtype", TensorPython_set_dtype, METH_VARARGS, R"mydelimiter(
                                 Set the tensor's data type.

                                 Arg:
                                     dtype (:class:`mindspore.dtype`): The type of output tensor.

                                 Examples:
                                     >>> data = mindspore.Tensor(np.ones((1, 2), np.float32))
                                     >>> data.set_dtype(mindspore.int32)
                                     mindspore.int32
                                 )mydelimiter"},
  {"offload", TensorPython_offload, METH_VARARGS, R"mydelimiter(
                                 Offload tensor data to file.

                                 Arg:
                                     str : file path to save tensor data.
                                 Returns:
                                     bool, whether the tensor offload success.
                                 Examples:
                                     >>> data = mindspore.Tensor(np.ones((1, 2), np.float32))
                                     >>> data.offload('./test.data')
                                     True
                                 )mydelimiter"},
  {"offload_file_path", TensorPython_get_offload_file_path, METH_NOARGS, R"mydelimiter(
                                 Offload file path for tensor.

                                 Returns:
                                    str, offload file path for tensor.
                                 Examples:
                                     >>> data = mindspore.Tensor(np.ones((1, 2), np.float32))
                                     >>> ret = data.offload('./test.data')
                                     >>> ret = (data.offload_file_path() != '')
                                     True
                                 )mydelimiter"},
  {"move_to", TensorPython_move_to, METH_VARARGS, R"mydelimiter(
                                  Copy tensor between host and device asynchronously if blocking=False,
                                  otherwise synchronously. if the arg `to`=`CPU`, means D2H copy;
                                  if the arg `to`=`GPU` or `to`=`ASCEND`, means H2D copy.

                                  Args:
                                      str: A string, "CPU" or "ASCEND" or "GPU".
                                      bool: A bool type value, Default: ``True`` .

                                  Returns:
                                         Tensor, with the same type and shape as the "self".

                                 Examples:
                                     >>> data = mindspore.Tensor(np.ones((1, 2), np.float32))
                                     >>> ret = data.move_to("CPU")
                                 )mydelimiter"},
  {"_set_user_data", TensorPy_set_user_data, METH_VARARGS, "Set user data for a tensor."},
  {"_get_user_data", TensorPy_get_user_data, METH_VARARGS, "Get user data for a tensor."},
  {"set_cast_dtype", (PyCFunction)TensorPython_set_cast_dtype, METH_VARARGS | METH_KEYWORDS,
   "Set the casting data type for the tensor."},
  {"wait_pipeline", (PyCFunction)TensorPython_execute_lazy_task, METH_NOARGS,
   "Execute pending tasks in the tensor pipeline."},
  {"is_contiguous", (PyCFunction)TensorPython_is_contiguous, METH_NOARGS,
   "Check if the tensor is contiguous in memory."},
  {"is_complex", (PyCFunction)TensorPython_is_complex, METH_NOARGS, R"mydelimiter(
                              For details, please refer to :func:`mindspore.ops.is_complex`.

                              Examples
                                  >>> x = mindspore.Tensor([1 + 1j], dtype=mindspore.complex128)
                                  >>> y = mindspore.Tensor([1], dtype=mindspore.int32)
                                  >>> print(x.is_complex())
                                  True
                                  >>> print(y.is_complex())
                                  False
                              )mydelimiter"},
  {"is_signed", (PyCFunction)TensorPython_is_signed, METH_NOARGS, R"mydelimiter(
                              Judge whether the data type of tensor is a signed data type.

                              Returns:
                                  Bool. If the dtype of the tensor is a signed data type, return True. Otherwise,
                                  return False.

                              Examples:
                                  >>> import mindspore as ms
                                  >>> x = ms.Tensor([1, 2, 3], ms.int64)
                                  >>> y = ms.Tensor([1, 2, 3], ms.uint64)
                                  >>> output = x.is_signed()
                                  >>> output2 = y.is_signed()
                                  >>> print(output)
                                  True
                                  >>> print(output2)
                                  False
                              )mydelimiter"},
  {"stride", (PyCFunction)TensorPython_get_stride, METH_NOARGS, "Get the stride of the tensor."},
  {"storage_offset", (PyCFunction)TensorPython_get_storage_offset, METH_NOARGS,
   "Get the storage offset of the tensor."},
  {"register_hook", (PyCFunction)RegisterTensorBackwardHook, METH_STATIC | METH_VARARGS,
   "Register a backward hook for a tensor."},
  {"remove_hook", (PyCFunction)RemoveTensorBackwardHook, METH_STATIC | METH_VARARGS,
   "Remove a backward hook for a tensor using its handle ID."},
  {"__str__", (PyCFunction)TensorPython_ToString, METH_NOARGS, "Return a string representation of the tensor."},
  {"_offload", (PyCFunction)TensorPython_SetOffload, METH_STATIC | METH_VARARGS, "Set offload for the tensor."},
  {"set_device_address", TensorPython_set_device_address, METH_VARARGS, "Set the device address for the tensor."},
  {"__getitem__", (PyCFunction)TensorPython_GetItem, METH_VARARGS, "Get item from TensorPy"},
  {"__setitem__", (PyCFunction)TensorPython_SetItem, METH_VARARGS, "Set item to TensorPy"},
  {"__getstate__", (PyCFunction)TensorPython_getstate, METH_VARARGS, "Get the state of the TensorPy object"},
  {"__setstate__", (PyCFunction)TensorPython_setstate, METH_VARARGS, "Set the state of the TensorPy object"},
  {"_item", (PyCFunction)TensorPython_GetNewItem, METH_VARARGS | METH_KEYWORDS, R"mydelimiter(
                               Return the value of this tensor as standard Python number.
                               This only works for tensors with one element.

                               Returns:
                                   A scalar, type is defined by the dtype of the Tensor.

                               Examples:
                                   # index is None:
                                   >>> t = mindspore.Tensor([1])
                                   >>> t.item()
                                   1
                               )mydelimiter"},
  {"_tolist", (PyCFunction)TensorPython_ToList, METH_VARARGS, R"mydelimiter(
                                Convert a Tensor to List. If the input is Tensor scalar,
                                a Python scalar will be returned.

                                Returns:
                                    List or Python scalar.

                                Examples:
                                    >>> x = ms.Tensor([[1, 2, 3], [4, 5, 6]])
                                    >>> out1 = x.tolist()
                                    >>> print(out1)
                                    [[1, 2, 3], [4, 5, 6]]
                                    >>> out2 = x[0][0].tolist()
                                    >>> print(out2)
                                    1
                                )mydelimiter"},
  {"_has_auto_grad", (PyCFunction)TensorPython_HasAutoGrad, METH_VARARGS | METH_KEYWORDS, "HasAutoGrad."},
  {"hooks", (PyCFunction)TensorPython_GetHooks, METH_VARARGS | METH_KEYWORDS, "get hooks."},
  {"storage", (PyCFunction)TensorPython_Storage, METH_VARARGS | METH_KEYWORDS, R"mydelimiter(
                                Returns the tensor's storage, which is dtype-agnostic.
                                Supported on the CPU/GPU/Ascend platform.

                                Returns:
                                    UntypedStorage, the underlying storage implementation.

                                Raises:
                                    RuntimeError: The storage of the tensor does not exist.
                                )mydelimiter"},
  {"untyped_storage", (PyCFunction)TensorPython_Storage, METH_VARARGS | METH_KEYWORDS, R"mydelimiter(
                                Returns the tensor's storage, which is dtype-agnostic.
                                Supported on the CPU/GPU/Ascend platform.

                                Returns:
                                    UntypedStorage, the underlying storage implementation.

                                Raises:
                                    RuntimeError: The storage of the tensor does not exist.
                                )mydelimiter"},
  {"_data_ptr", (PyCFunction)TensorPython_GetDataPtr, METH_VARARGS, "get Data ptr."},
  {"_need_contiguous", (PyCFunction)TensorPython_NeedContiguous, METH_VARARGS | METH_KEYWORDS, "need Contiguous."},
  {"_load", (PyCFunction)TensorPython_SetLoad, METH_VARARGS, "SetLoad."},
  {"requires_grad_", (PyCFunction)TensorPython_RequiresGrad, METH_VARARGS, "RequiresGrad."},
  {"_retain_grad", (PyCFunction)TensorPython_RetainGrad, METH_NOARGS, "Set the tensor needs to retain the gradient."},
  {"_shared_host_memory_with_device_", (PyCFunction)TensorPython_SetSharedMemory, METH_NOARGS,
   "shared host memory with device."},
  {"from_dlpack", (PyCFunction)TensorPython_FromDLPack, METH_STATIC | METH_VARARGS, "from_dlpack."},
  {"to_dlpack", (PyCFunction)TensorPython_ToDLPack, METH_VARARGS, "to_dlpack."},
  {"set_", (PyCFunction)TensorPython_Set, METH_VARARGS | METH_KEYWORDS, R"mydelimiter(
                                set_(source=None, storage_offset=0, size=None, stride=None) -> Tensor

                                Sets the underlying storage, size, and stride. If source is a tensor, the
                                self tensor will share the same storage with it, along with the same size
                                and stride. Modifications to elements of one tensor will be reflected in
                                the other.

                                This method supports multiple parameter combinations, with the valid call
                                signatures as follows:

                                - ``set_() -> Tensor``:
                                  Parameterless call that sets the current tensor to an uninitialized empty tensor.

                                - ``set_(source: Storage) -> Tensor``:
                                  Sets the underlying storage of the `self` tensor to the specified ``Storage`` .

                                - ``set_(source: Storage, storage_offset: int,
                                  size: tuple | list, stride: tuple | list) -> Tensor``:
                                  Sets the underlying storage of the `self` tensor to the specified ``Storage``,
                                  and simultaneously sets the `size` and `stride` of the `self` tensor to the
                                  provided size and stride.

                                - ``set_(source: Tensor) -> Tensor``:
                                  Makes the `self` tensor share the same underlying storage as the `source` tensor,
                                  and the `storage_offset`, `size`, and `stride` of the `self` tensor
                                  are the same as those of the `source` tensor.

                                - ``set_(source: Tensor, storage_offset: int,
                                  size: tuple | list, stride: tuple | list) -> Tensor``:
                                  Makes the `self` tensor share the same underlying storage as the `source` tensor,
                                  and simultaneously sets the `size` and `stride` of the `self` tensor to the
                                  provided size and stride.

                                Note:
                                    - If the device of the current tensor when calling `set_` is ``CPU`` and
                                      it needs to be used on ``Ascend`` subsequently, it is recommended to
                                      explicitly copy the tensor to Ascend for use.
                                    - If the device of the current tensor when calling `set_` is ``CPU``,
                                      setting a non-contiguous underlying storage for the tensor will cause
                                      subsequent in-place modifications on CPU to not take effect.

                                Args:
                                    source (Tensor or Storage): The Tensor or Storage that needs to share the
                                        underlying storage.
                                    storage_offset (int): Specifies the offset of the current tensor relative
                                        to the underlying storage.
                                    size (tuple or list): Specifies the size of the current tensor in the
                                        underlying storage.
                                    stride (tuple or list, optional): Specifies the stride of the current tensor
                                        in the underlying storage. Default: ``None``, which uses row-contiguous
                                        strides by default.

                                Raises:
                                    TypeError: The input parameter type does not meet the requirements,
                                        or the number of input parameters does not match.
                                    RuntimeError: If the passed size is the same as the original size of self,
                                        the underlying size being set exceeds the underlying size of source.
                                    RuntimeError: The passed storage_offset is less than 0.
                                    RuntimeError: The set size contains a value less than 0.
                                    RuntimeError: The set stride contains a value less than 0.
                                    RuntimeError: The number of elements in the set size and stride is not the same.
                                    RuntimeError: The number of elements in the set size exceeds 8.
                                    RuntimeError: When source is a Tensor and parameters such as size are provided,
                                        but the source tensor is non-contiguous.
                                    RuntimeError: When source is of Tensor and no other parameters are provided,
                                        the dtype of the self tensor and source are different.
                                    RuntimeError: When source is of Storage, the dtype of the self tensor
                                        and source are different.
                                    RuntimeError: The device of the self tensor and source is not the same.

                                Examples:
                                    >>> import mindspore as ms
                                    >>> import numpy as np
                                    >>> data = ms.Tensor([10, 20, 30], dtype = ms.float32)
                                    >>> target = ms.Tensor(np.zeros(3))
                                    >>> print(target)
                                    [0., 0., 0.]
                                    >>> target.set_(data)
                                    >>> print(target)
                                    [10., 20., 30.]
                                )mydelimiter"},
  {NULL, NULL, 0, NULL}};

extern void TensorPy_pydealloc(PyObject *obj) {
  PyType<TensorPy> *self = reinterpret_cast<PyType<TensorPy> *>(obj);
  // Init tensor failed and don't need to exec ~TensorPy.
  if (self->value.IsInitFinished()) {
    self->value.~TensorPy();
  } else {
    MS_LOG(WARNING) << "The tensor has not complete initialization and no need to execute destructor.";
  }
  // release Python self
  Py_TYPE(obj)->tp_free(obj);
}

void RegPyTensorMethods() {
  int total_size = 0;
  for (auto &arr : {Tensor_methods, TensorMethods}) {
    for (int i = 0; arr[i].ml_name != NULL; i++) total_size++;
  }

  // alloc
  PyMethodDef *merged = new PyMethodDef[total_size + 1];  // +1 use to set end
  int idx = 0;
  for (auto &arr : {Tensor_methods, TensorMethods}) {
    for (int i = 0; arr[i].ml_name != NULL; i++) {
      merged[idx++] = arr[i];
    }
  }
  merged[idx] = {NULL, NULL, 0, NULL};  // end tig
  TensorPyType->tp_methods = merged;
}
void RegPyTensor(py::module *m) {
  m->def(
    "_sparse_inplace_result",
    [](const py::object &input, const py::object &result) {
      // Resolve the framework's existing frontend future, including exceptions.
      // Fixed-shape kernels can still be pending on the ordinary backend queue.
      auto output_tensor = ConvertToTensor(result);
      if (output_tensor != ConvertToTensor(input)) {
        MS_EXCEPTION(RuntimeError) << "Sparse inplace result must retain the input Tensor.";
      }
      return input;
    },
    py::arg("input"), py::arg("result"));
  m->def(
    "_sparse_tensor_metadata",
    [](const py::object &object) {
      auto *wrapper = ConvertPyObject2TensorPyType(object);
      if (wrapper->value.has_side_effect()) {
        runtime::Pipeline::Get().WaitFrontend();
      }
      auto tensor = ConvertToTensor(object);
      MS_EXCEPTION_IF_NULL(tensor);
      py::dict result;
      result["layout"] = static_cast<int>(tensor->layout());
      if (tensor->has_sparse_storage()) {
        if (tensor->is_sparse()) {
          const auto &data = static_cast<const tensor::SparseCooTensorData &>(*tensor->sparse_data());
          result["sparse_dim"] = data.sparse_dim();
          result["dense_dim"] = data.dense_dim();
        } else {
          const auto &data = static_cast<const tensor::SparseCompressedData &>(*tensor->sparse_data());
          result["sparse_dim"] = 2;
          result["dense_dim"] = data.dense_dim();
        }
        result["nnz"] = tensor->nnz();
        result["coalesced"] = tensor->is_sparse() && tensor->is_coalesced();
      }
      return result;
    },
    py::arg("object"));
  PyHeapTypeObject *heap_type = reinterpret_cast<PyHeapTypeObject *>(PyType_Type.tp_alloc(&PyType_Type, 0));
  if (!heap_type) {
    MS_LOG(ERROR) << "heap_type is null";
    return;
  }

  static const char *type_name = "TensorPy";
  PyObjectPtr name = SafePtr1(PyUnicode_FromString(type_name));
  PyObjectPtr qualname = SafePtr1(PyUnicode_FromString(type_name));

  heap_type->ht_name = name.release();
  heap_type->ht_qualname = qualname.release();
  TensorPyType = &heap_type->ht_type;
  TensorPyType->tp_name = type_name;
  TensorPyType->tp_basicsize = sizeof(PyType<TensorPy>);
  TensorPyType->tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HEAPTYPE;
  TensorPyType->tp_new = TensorPy_pynew;
  TensorPyType->tp_init = TensorPy_pyinit;
  TensorPyType->tp_getset = PyTensorPython_getseters;
  TensorPyType->tp_dealloc = TensorPy_pydealloc;
  RegPyTensorMethods();
  if (PyType_Ready(TensorPyType) < 0) {
    MS_LOG(ERROR) << "TensorPyType ready < 0";
    return;
  }
  // set __module__
  PyObject *module_name = PyUnicode_FromString("mindspore._c_expression");
  if (module_name == NULL) {
    return;
  }
  if (PyObject_SetAttrString(reinterpret_cast<PyObject *>(TensorPyType), "__module__", module_name) < 0) {
    Py_DECREF(module_name);
    return;
  }
  Py_DECREF(module_name);
  PyObject *abc_meta = PyObjManager::Get().GetAbcModule();
  if (abc_meta == nullptr) {
    PyErr_Print();
    return;
  }
  PyObject *ABCMeta = PyObject_GetAttrString(abc_meta, "ABCMeta");
  if (ABCMeta == nullptr) {
    PyErr_Print();
    return;
  }
  if (PyObject_SetAttrString(reinterpret_cast<PyObject *>(TensorPyType), "__metaclass__", ABCMeta) < 0) {
    PyErr_Print();
    return;
  }
  SetTensorPyType(TensorPyType);
  TensorPyType = GetTensorPyType();
  m->add_object("TensorPy", reinterpret_cast<PyObject *>(TensorPyType));
}

void RegMetaTensor(const py::module *m) {
  // Define TensorData as a python class so that ownership of tensor data can be managed.
  (void)py::class_<TensorData, TensorDataPtr>(*m, "_TensorData");
  (void)py::class_<DeviceAddress, DeviceAddressPtr>(*m, "_DeviceAddress");
}

void RegCSRTensor(const py::module *m) {
  // Define python CSRTensor class.
  (void)py::class_<CSRTensor, std::shared_ptr<CSRTensor>>(*m, "CSRTensor")
    .def(py::init(
           [](const py::object &indptr, const py::object &indices, const py::object &values, const py::tuple &shape) {
             return std::make_shared<CSRTensor>(ConvertToTensor(indptr), ConvertToTensor(indices),
                                                ConvertToTensor(values), TensorPyImpl::GetShapeFromTuple(shape));
           }),
         py::arg("indptr"), py::arg("indices"), py::arg("values"), py::arg("shape"))
    .def(py::init([](const py::object &csr_tensor) {
           auto csr_tensor_ = csr_tensor.cast<CSRTensorPtr>().get();
           return std::make_shared<CSRTensor>(*csr_tensor_);
         }),
         py::arg("input"))
    .def_property_readonly("_shape", CSRTensorPy::GetPyTupleShape)
    .def_property_readonly("_dtype", &CSRTensor::Dtype)
    .def_property_readonly("_indptr", CSRTensorPy::GetIndptr)
    .def_property_readonly("_indices", CSRTensorPy::GetIndices)
    .def_property_readonly("_values", CSRTensorPy::GetValues)
    .def("__str__", &CSRTensor::ToString)
    .def("__repr__", &CSRTensor::ToString);
}

void RegCOOTensor(const py::module *m) {
  // Define python COOTensor class.
  (void)py::class_<COOTensor, std::shared_ptr<COOTensor>>(*m, "COOTensor")
    .def(py::init([](const py::object &indices, const py::object &values, const py::tuple &shape) {
           return std::make_shared<COOTensor>(ConvertToTensor(indices), ConvertToTensor(values),
                                              TensorPyImpl::GetShapeFromTuple(shape));
         }),
         py::arg("indices"), py::arg("values"), py::arg("shape"))
    .def(py::init([](const py::object &coo_tensor) {
           auto coo_tensor_ = coo_tensor.cast<COOTensorPtr>().get();
           return std::make_shared<COOTensor>(*coo_tensor_);
         }),
         py::arg("input"))
    .def_property_readonly("_shape", COOTensorPy::GetPyTupleShape)
    .def_property_readonly("_dtype", &COOTensor::Dtype)
    .def_property_readonly("_indices", COOTensorPy::GetIndices)
    .def_property_readonly("_values", COOTensorPy::GetValues)
    .def("__str__", &COOTensor::ToString)
    .def("__repr__", &COOTensor::ToString);
}

void RegRowTensor(const py::module *m) {
  // Define python RowTensor class.
  (void)py::class_<RowTensor, std::shared_ptr<RowTensor>>(*m, "RowTensor")
    .def(py::init([](const py::object &indices, const py::object &values, const py::tuple &shape) {
           return std::make_shared<RowTensor>(ConvertToTensor(indices), ConvertToTensor(values),
                                              TensorPyImpl::GetShapeFromTuple(shape));
         }),
         py::arg("indices"), py::arg("values"), py::arg("shape"))
    .def(py::init([](const py::object &row_tensor) {
           auto row_tensor_ = row_tensor.cast<RowTensorPtr>().get();
           return std::make_shared<RowTensor>(*row_tensor_);
         }),
         py::arg("input"))
    .def_property_readonly("_shape", RowTensorPy::GetPyTupleShape)
    .def_property_readonly("_dtype", &RowTensor::Dtype)
    .def_property_readonly("_indices", RowTensorPy::GetIndices)
    .def_property_readonly("_values", RowTensorPy::GetValues)
    .def("__str__", &RowTensor::ToString)
    .def("__repr__", &RowTensor::ToString);
}
}  // namespace tensor
}  // namespace mindspore
