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

#include "include/pynative/utils/pyboost/layout_dispatch.h"
#include <array>
#include <algorithm>
#include <limits>
#include <memory>
#include <cstring>
#include <string>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "ir/tensor_new.h"
#include "abstract/abstract_value.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "kernel/cpu/op_plugin/sparse_bridge_v1.h"
#include "ops_utils/dl_utils.h"
#include "ops_utils/op_utils.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/pynative/utils/pyboost/functions/auto_grad_guard.h"
#include "include/utils/pynative/common_utils.h"
#include "include/runtime/pipeline/pipeline.h"

namespace mindspore::kernel::pyboost {
namespace {
using TensorPtr = tensor::TensorPtr;
using Layout = tensor::TensorLayout;
using Desc = MsSparseTensorV1;
using Arg = MsSparseArgV1;
const std::unordered_set<std::string> kSparseOps{"SparseTensorMakeCoo", "SparseTensorMakeCsr",   "SparseTensorCoalesce",
                                                 "SparseTensorValues",  "SparseTensorComponent", "SparseTensorToDense",
                                                 "SparseTensorToCoo",   "SparseTensorToCsr",     "SparseTensorMask",
                                                 "SparseTensorResize",  "SparseTensorTranspose", "SparseTensorDetach"};
const std::unordered_set<std::string> kExistingOps{
  "Neg",  "Clone",     "Cast",      "Add",          "AddExt",      "InplaceAddExt", "Mul",
  "Muls", "MulScalar", "ZerosLike", "ZerosLikeExt", "InplaceZero", "InplaceCopy"};

// Schema argument positions are retained, including non-Tensor slots. An empty
// pattern slot describes a scalar/shape/None argument and cannot match a Tensor.
constexpr uint8_t kNonTensor = 1;
constexpr uint8_t kDense = 2;
constexpr uint8_t kCoo = 4;
constexpr uint8_t kCsr = 8;
constexpr uint8_t kSparse = kCoo | kCsr;
constexpr uint8_t kAnyTensor = kDense | kSparse;
struct LayoutRegistration {
  std::string name;
  std::vector<uint8_t> pattern;
};
const std::vector<LayoutRegistration> &LayoutRegistrations() {
  static const std::vector<LayoutRegistration> entries{
    {"SparseTensorMakeCoo", {kDense, kDense, kNonTensor, kNonTensor, kNonTensor}},
    {"SparseTensorMakeCsr", {kDense, kDense, kDense, kNonTensor, kNonTensor}},
    {"SparseTensorCoalesce", {kCoo}},
    {"SparseTensorValues", {kSparse}},
    {"SparseTensorComponent", {kSparse, kNonTensor}},
    {"SparseTensorToDense", {kSparse, kNonTensor}},
    {"SparseTensorToCoo", {kAnyTensor, kNonTensor}},
    {"SparseTensorToCsr", {kAnyTensor}},
    {"SparseTensorMask", {kDense | kCoo, kCoo}},
    {"SparseTensorResize", {kCoo, kNonTensor, kNonTensor, kNonTensor, kNonTensor}},
    {"InplaceZero", {kSparse}},
    {"InplaceCopy", {kCoo, kCoo, kNonTensor}},
    {"InplaceCopy", {kCsr, kCsr, kNonTensor}},
    {"SparseTensorTranspose", {kCoo, kNonTensor, kNonTensor}},
    {"SparseTensorDetach", {kSparse}},
    {"Neg", {kSparse}},
    {"Clone", {kSparse}},
    {"Cast", {kSparse, kNonTensor}},
    {"ZerosLike", {kSparse}},
    {"ZerosLikeExt", {kSparse, kNonTensor}},
    {"Add", {kDense, kSparse}},
    {"Add", {kSparse, kDense}},
    {"Add", {kCoo, kCoo}},
    {"Add", {kCsr, kCsr}},
    {"AddExt", {kDense, kCoo, kNonTensor}},
    {"AddExt", {kCoo, kCoo, kNonTensor}},
    {"InplaceAddExt", {kDense, kCoo, kNonTensor}},
    {"Mul", {kSparse, kDense}},
    {"Mul", {kDense, kSparse}},
    {"Muls", {kSparse, kNonTensor}},
    {"MulScalar", {kSparse, kNonTensor}}};
  return entries;
}
void ValidateLayoutSignature(const std::string &name, const ValuePtrList &args) {
  std::vector<uint8_t> signature;
  std::ostringstream description;
  for (const auto &arg : args) {
    if (arg->isa<tensor::Tensor>()) {
      const auto tensor = arg->cast<TensorPtr>();
      signature.push_back(static_cast<uint8_t>(kDense << static_cast<uint8_t>(tensor->layout())));
      description << tensor::TensorLayoutName(tensor->layout()) << " ";
      if (tensor->device_type() != device::DeviceType::kCPU) {
        MS_EXCEPTION(TypeError) << name << " requires all Tensor arguments and components on CPU.";
      }
    } else {
      signature.push_back(kNonTensor);
      description << "scalar/shape/None ";
      if (HasSparseValue(arg)) MS_EXCEPTION(TypeError) << name << " has no sparse TensorList implementation.";
    }
  }
  for (const auto &entry : LayoutRegistrations()) {
    if (entry.name != name || entry.pattern.size() != signature.size()) continue;
    bool matches = true;
    for (size_t i = 0; i < signature.size(); ++i) matches &= (entry.pattern[i] & signature[i]) != 0;
    if (matches) return;
  }
  MS_EXCEPTION(TypeError) << name << " has no CPU sparse implementation for ordered inputs: " << description.str();
}

const MsSparseBridgeV1 &Bridge() {
  auto handle = ops::GetOpPluginHandle();
  if (handle == nullptr) {
    MS_EXCEPTION(RuntimeError) << "CPU sparse Tensor execution requires MS_OP_PLUGIN_PATH with sparse bridge V1.";
  }
  using Query = const MsSparseBridgeV1 *(*)();
  auto query = reinterpret_cast<Query>(DL_SYM(handle, "OpPluginGetSparseBridgeV1"));
  if (query == nullptr) MS_EXCEPTION(RuntimeError) << "The loaded CPU plugin does not support sparse bridge V1.";
  // MS_EXCEPTION above throws; cppcheck 1.90 does not expand the logging macro.
  // cppcheck-suppress nullPointerRedundantCheck
  const auto *api = query();
  if (api == nullptr || api->version != MS_SPARSE_BRIDGE_VERSION ||
      api->struct_size < offsetof(MsSparseBridgeV1, execute_out) || api->supports == nullptr ||
      api->execute == nullptr || api->describe == nullptr || api->copy_result == nullptr || api->release == nullptr) {
    MS_EXCEPTION(RuntimeError) << "Incompatible CPU sparse bridge ABI.";
  }
  // The incompatible-ABI branch above always throws.
  // cppcheck-suppress nullPointerRedundantCheck
  return *api;
}

struct TensorDescriptor {
  TensorPtr tensor;
  std::string dtype;
  ShapeVector strides;
  std::vector<std::unique_ptr<TensorDescriptor>> owners;
  std::vector<Desc> components;
  Desc desc{};
  explicit TensorDescriptor(TensorPtr value) : tensor(std::move(value)) {
    desc.version = MS_SPARSE_BRIDGE_VERSION;
    desc.struct_size = sizeof(Desc);
    if (tensor->device_type() != device::DeviceType::kCPU) {
      MS_EXCEPTION(TypeError)
        << "CPU sparse bridge requires CPU components; implicit device migration is not supported.";
    }
    dtype = TypeIdToString(tensor->data_type(), true);
    desc.dtype = dtype.c_str();
    desc.layout = static_cast<uint32_t>(tensor->layout());
    desc.shape = tensor->shape().data();
    desc.ndim = tensor->shape().size();
    if (tensor->has_sparse_storage()) {
      desc.coalesced = tensor->is_sparse() && tensor->is_coalesced();
      std::vector<TensorPtr> buffers;
      if (tensor->is_sparse()) {
        const auto &data = static_cast<const tensor::SparseCooTensorData &>(*tensor->sparse_data());
        buffers = {data.indices(), data.values()};
      } else if (tensor->is_sparse_csr()) {
        const auto &data = static_cast<const tensor::SparseCompressedData &>(*tensor->sparse_data());
        // Bridge V1 only implements unbatched scalar CSR kernels.
        if (data.batch_dim() != 0 || data.dense_dim() != 0) {
          MS_EXCEPTION(TypeError) << "CPU sparse bridge V1 requires two-dimensional scalar CSR.";
        }
        buffers = {data.compressed_indices(), data.plain_indices(), data.values()};
      } else {
        MS_EXCEPTION(TypeError) << "CPU sparse bridge V1 does not support "
                                << tensor::TensorLayoutName(tensor->layout());
      }
      for (const auto &component : buffers) {
        owners.push_back(std::make_unique<TensorDescriptor>(component));
        components.push_back(owners.back()->desc);
      }
      desc.components = components.data();
      desc.component_count = components.size();
    } else {
      const auto &address = tensor->device_address();
      MS_EXCEPTION_IF_NULL(address);
      desc.data = address->GetMutablePtr();
      desc.capacity_bytes = address->GetSize();
      strides = tensor->stride();
      desc.strides = strides.data();
      desc.storage_offset = tensor->storage_offset();
    }
  }
};

TensorPtr AsTensor(const ValuePtr &value) {
  auto tensor = value->cast<TensorPtr>();
  MS_EXCEPTION_IF_NULL(tensor);
  return tensor;
}
TensorPtr DetachedAlias(const TensorPtr &tensor) {
  auto alias = std::make_shared<tensor::Tensor>(*tensor);
  alias->set_auto_grad_meta_data(nullptr);
  alias->set_need_pipeline_sync(true);
  return alias;
}
TypeId BridgeType(const char *dtype) {
  static const std::unordered_map<std::string, TypeId> types{
    {"bool", kNumberTypeBool},         {"uint8", kNumberTypeUInt8},         {"int8", kNumberTypeInt8},
    {"int16", kNumberTypeInt16},       {"int32", kNumberTypeInt32},         {"int64", kNumberTypeInt64},
    {"float16", kNumberTypeFloat16},   {"float32", kNumberTypeFloat32},     {"float64", kNumberTypeFloat64},
    {"bfloat16", kNumberTypeBFloat16}, {"complex64", kNumberTypeComplex64}, {"complex128", kNumberTypeComplex128}};
  if (dtype == nullptr || types.count(dtype) == 0) MS_EXCEPTION(TypeError) << "Unsupported sparse plugin result dtype.";
  return types.at(dtype);
}
// Publish concrete shapes only inside the existing frontend task, after execution.
void UpdateResult(const TensorPtr &output, const Desc &desc) {
  if (desc.version != MS_SPARSE_BRIDGE_VERSION || desc.struct_size < sizeof(Desc) || desc.ndim > 64 ||
      (desc.ndim != 0 && desc.shape == nullptr) || desc.layout != static_cast<uint32_t>(output->layout()) ||
      BridgeType(desc.dtype) != output->data_type()) {
    MS_EXCEPTION(RuntimeError) << "Invalid plugin output spec.";
  }
  ShapeVector shape;
  if (desc.ndim != 0) shape.assign(desc.shape, desc.shape + desc.ndim);
  size_t elements = 1;
  for (auto dim : shape) {
    if (dim < 0 || (dim != 0 && elements > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim))) {
      MS_EXCEPTION(RuntimeError) << "Invalid output shape.";
    }
    elements *= static_cast<size_t>(dim);
  }
  if (!output->has_sparse_storage()) {
    if (elements > output->device_address()->GetSize() / output->DataItemSize()) {
      MS_EXCEPTION(RuntimeError) << "Plugin output exceeds MindSpore allocated capacity.";
    }
    output->set_shape(shape);
    return;
  }
  const bool coo = output->is_sparse();
  if (desc.components == nullptr || desc.component_count != (coo ? 2 : 3)) {
    MS_EXCEPTION(RuntimeError) << "Invalid sparse output components.";
  }
  if (coo) {
    const auto &data = static_cast<const tensor::SparseCooTensorData &>(*output->sparse_data());
    auto indices = data.indices();
    auto values = data.values();
    UpdateResult(indices, desc.components[0]);
    UpdateResult(values, desc.components[1]);
    output->SetSparseStorage(
      shape, std::make_shared<tensor::SparseCooTensorData>(indices, values, shape, desc.coalesced != 0));
  } else {
    const auto &data = static_cast<const tensor::SparseCompressedData &>(*output->sparse_data());
    auto compressed = data.compressed_indices();
    auto plain = data.plain_indices();
    auto values = data.values();
    UpdateResult(compressed, desc.components[0]);
    UpdateResult(plain, desc.components[1]);
    UpdateResult(values, desc.components[2]);
    output->SetSparseStorage(
      shape, std::make_shared<tensor::SparseCompressedData>(output->layout(), compressed, plain, values, shape));
  }
}

void PackPluginArgument(const ValuePtr &value, Arg *arg, ShapeVector *list,
                        std::vector<std::unique_ptr<TensorDescriptor>> *owners) {
  if (value->isa<tensor::Tensor>()) {
    owners->push_back(std::make_unique<TensorDescriptor>(AsTensor(value)));
    arg->kind = 1;
    arg->tensor = &owners->back()->desc;
  } else if (value->isa<ValueSequence>()) {
    *list = GetValue<ShapeVector>(value);
    arg->kind = 4;
    arg->integers = list->data();
    arg->count = list->size();
  } else if (value->isa<Int64Imm>()) {
    arg->kind = 2;
    arg->integer = GetValue<int64_t>(value);
  } else if (value->isa<BoolImm>()) {
    arg->kind = 2;
    arg->integer = GetValue<bool>(value);
  } else if (value->isa<FP32Imm>()) {
    arg->kind = 3;
    arg->real = GetValue<float>(value);
  } else if (value->isa<FP64Imm>()) {
    arg->kind = 3;
    arg->real = GetValue<double>(value);
  } else if (!value->isa<None>()) {
    MS_EXCEPTION(TypeError) << "Unsupported sparse plugin argument " << value->ToString();
  }
}

bool HasPluginDtypeArgument(const std::string &name, const ValuePtrList &values) {
  return name == "Cast" || (name == "ZerosLikeExt" && !values[1]->isa<None>());
}

TensorPtr PluginCall(const std::string &name, const ValuePtrList &values, const TensorPtr &output = nullptr,
                     bool dynamic = false) {
  const auto &api = Bridge();
  if (!api.supports(name.c_str())) MS_EXCEPTION(TypeError) << "CPU sparse plugin does not support " << name;
  std::vector<std::unique_ptr<TensorDescriptor>> owners;
  std::vector<ShapeVector> lists(values.size());
  std::vector<std::string> strings(values.size());
  std::vector<Arg> args(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    PackPluginArgument(values[i], &args[i], &lists[i], &owners);
  }
  if (HasPluginDtypeArgument(name, values)) {
    strings[1] = TypeIdToString(static_cast<TypeId>(GetValue<int64_t>(values[1])), true);
    args[1].kind = 5;
    args[1].text = strings[1].c_str();
  }
  std::array<char, 4096> error{};
  if (output != nullptr && !dynamic && api.struct_size >= offsetof(MsSparseBridgeV1, execute_dynamic_out) &&
      api.execute_out != nullptr) {
    // Descriptor members are consumed by the external C ABI function pointer.
    // cppcheck-suppress unreadVariable
    TensorDescriptor target(output);
    if (api.execute_out(name.c_str(), args.data(), args.size(), &target.desc, error.data(), error.size()) != 0) {
      MS_EXCEPTION(RuntimeError) << "CPU sparse " << name << ": " << error.data();
    }
    return output;
  }
  void *raw = nullptr;
  const bool dynamic_out = dynamic && api.struct_size >= sizeof(MsSparseBridgeV1) && api.execute_dynamic_out != nullptr;
  int status;
  if (dynamic_out) {
    // Descriptor members are consumed by the external C ABI function pointer.
    // cppcheck-suppress unreadVariable
    TensorDescriptor target(output);
    status =
      api.execute_dynamic_out(name.c_str(), args.data(), args.size(), &target.desc, &raw, error.data(), error.size());
  } else {
    status = api.execute(name.c_str(), args.data(), args.size(), &raw, error.data(), error.size());
  }
  std::unique_ptr<void, decltype(api.release)> result(raw, api.release);
  if (status != 0) MS_EXCEPTION(RuntimeError) << "CPU sparse " << name << ": " << error.data();
  if (name == "InplaceAddExt" || name == "SparseValidate") return AsTensor(values[0]);
  MS_EXCEPTION_IF_NULL(output);
  Desc spec{};
  spec.version = MS_SPARSE_BRIDGE_VERSION;
  spec.struct_size = sizeof(Desc);
  if (api.describe(result.get(), &spec, error.data(), error.size()) != 0) {
    MS_EXCEPTION(RuntimeError) << "Sparse output description failed: " << error.data();
  }
  if (dynamic) UpdateResult(output, spec);
  if (!dynamic_out) {
    // Older V1 plugins still copy into the caller-owned output, never allocate it.
    // Descriptor members are consumed by the external C ABI function pointer.
    // cppcheck-suppress unreadVariable
    TensorDescriptor target(output);
    if (api.copy_result(result.get(), &target.desc, error.data(), error.size()) != 0) {
      MS_EXCEPTION(RuntimeError) << "Sparse output copy failed: " << error.data();
    }
  }
  return output;
}

TensorPtr ResizeCooComponent(const TensorPtr &component, const ShapeVector &new_shape,
                             std::vector<std::pair<TensorPtr, TensorPtr>> *grown) {
  auto result = DetachedAlias(component);
  if (component->shape() == new_shape) return result;
  size_t elements = 1;
  for (auto size : new_shape) {
    if (size != 0 && elements > std::numeric_limits<size_t>::max() / static_cast<size_t>(size)) {
      MS_EXCEPTION(ValueError) << "Sparse resize capacity overflow.";
    }
    elements *= static_cast<size_t>(size);
  }
  const auto offset = component->storage_offset();
  if (elements > std::numeric_limits<size_t>::max() - offset ||
      elements + offset > static_cast<size_t>(std::numeric_limits<int64_t>::max()) / component->DataItemSize()) {
    MS_EXCEPTION(ValueError) << "Sparse resize capacity overflow.";
  }
  const auto capacity = elements == 0 ? 0 : elements + offset;
  const auto &address = component->device_address();
  if (capacity * component->DataItemSize() > address->GetSize()) {
    auto buffer =
      tensor::from_spec_fast(component->data_type(), {static_cast<int64_t>(capacity)}, device::DeviceType::kCPU);
    if (address->GetSize() != 0) {
      std::memcpy(buffer->device_address()->GetMutablePtr(), address->GetMutablePtr(), address->GetSize());
    }
    result->set_device_address(buffer->device_address());
    grown->emplace_back(component, result);
  }
  result->set_shape(new_shape);
  ShapeVector strides(new_shape.size());
  int64_t stride = 1;
  for (size_t i = new_shape.size(); i > 0; --i) {
    strides[i - 1] = stride;
    const auto size = std::max<int64_t>(new_shape[i - 1], 1);
    if (stride > std::numeric_limits<int64_t>::max() / size) {
      MS_EXCEPTION(RuntimeError) << "Sparse resize stride calculation overflow.";
    }
    stride *= size;
  }
  result->set_storage_info(std::make_shared<TensorStorageInfo>(new_shape, strides, offset, new_shape, strides, true));
  return result;
}

// sparse_resize_ changes component metadata like dense resize_: preserve offsets,
// existing storage contents and aliases, and grow the shared allocation only when needed.
TensorPtr ResizeCoo(const TensorPtr &input, const ValuePtrList &args) {
  const auto shape = GetValue<ShapeVector>(args[1]);
  const auto dim = GetValue<int64_t>(args[2]);
  const auto dense_dim = GetValue<int64_t>(args[3]);
  const auto &old = static_cast<const tensor::SparseCooTensorData &>(*input->sparse_data());
  if (dim < 0 || dense_dim < 0 || dim > static_cast<int64_t>(shape.size()) ||
      dense_dim != static_cast<int64_t>(shape.size()) - dim ||
      std::any_of(shape.begin(), shape.end(), [](int64_t value) { return value < 0; })) {
    MS_EXCEPTION(ValueError) << "Invalid sparse resize shape or dimensions.";
  }
  if (input->nnz() != 0) {
    if (dim != old.sparse_dim() || dense_dim != old.dense_dim()) {
      MS_EXCEPTION(RuntimeError) << "Cannot change sparse/dense dimensions of a nonempty sparse Tensor.";
    }
    for (size_t i = 0; i < shape.size(); ++i) {
      if (shape[i] < input->shape()[i]) MS_EXCEPTION(RuntimeError) << "Cannot shrink a nonempty sparse Tensor.";
    }
  }
  std::vector<std::pair<TensorPtr, TensorPtr>> grown;
  ShapeVector values_shape{input->nnz()};
  values_shape.insert(values_shape.end(), shape.begin() + dim, shape.end());
  auto indices = ResizeCooComponent(old.indices(), {dim, input->nnz()}, &grown);
  auto values = ResizeCooComponent(old.values(), values_shape, &grown);
  auto data = std::make_shared<tensor::SparseCooTensorData>(indices, values, shape, old.is_coalesced());
  // Mirror dense set_'s ownership transfer while keeping the shared DevicePointer.
  for (const auto &[before, after] : grown) {
    const auto &old_address = before->device_address();
    const auto &new_address = after->device_address();
    auto old_pointer = old_address->device_pointer();
    auto replacement = new_address->device_pointer();
    auto ptr = old_pointer->ptr();
    auto deleter = old_pointer->deleter();
    auto allocator = old_pointer->allocator();
    auto from_pool = old_pointer->from_mem_pool();
    old_pointer->set_ptr(replacement->ptr());
    old_pointer->set_deleter(replacement->deleter());
    old_pointer->set_allocator(replacement->allocator());
    old_pointer->set_from_mem_pool(replacement->from_mem_pool());
    replacement->set_ptr(ptr);
    replacement->set_deleter(deleter);
    replacement->set_allocator(allocator);
    replacement->set_from_mem_pool(from_pool);
    old_address->SetSize(new_address->GetSize());
    after->set_device_address(old_address);
  }
  input->SetSparseStorage(shape, data);
  input->BumpVersion();
  return input;
}

TensorPtr MakeSparseTensor(const std::string &name, const ValuePtrList &args) {
  const bool coo = name == "SparseTensorMakeCoo";
  auto shape = GetValue<ShapeVector>(args[coo ? 2 : 3]);
  auto indices = DetachedAlias(AsTensor(args[coo ? 0 : 1]));
  auto values = DetachedAlias(AsTensor(args[coo ? 1 : 2]));
  std::shared_ptr<const tensor::SparseTensorData> data;
  if (coo) {
    data = std::make_shared<tensor::SparseCooTensorData>(indices, values, shape, GetValue<bool>(args[3]));
  } else {
    if (shape.size() != 2 || indices->shape().size() != 1 || values->shape().size() != 1 ||
        AsTensor(args[0])->shape().size() != 1) {
      MS_EXCEPTION(ValueError) << "sparse_csr_tensor currently requires two-dimensional scalar CSR.";
    }
    data = std::make_shared<tensor::SparseCompressedData>(Layout::kSparseCsr, DetachedAlias(AsTensor(args[0])), indices,
                                                          values, shape);
  }
  auto out = std::make_shared<tensor::Tensor>(shape, std::move(data));
  if (GetValue<bool>(args[4])) {
    runtime::Pipeline::Get().WaitForward();
    (void)PluginCall("SparseValidate", {out, args[4]});
  }
  return out;
}

TensorPtr SparseComponentAlias(const std::string &name, const TensorPtr &input, const ValuePtrList &args) {
  if (!input->has_sparse_storage()) MS_EXCEPTION(TypeError) << name << " requires sparse Tensor input.";
  const auto *coo =
    input->is_sparse() ? static_cast<const tensor::SparseCooTensorData *>(input->sparse_data().get()) : nullptr;
  const auto *compressed = tensor::IsSparseCompressed(input->layout())
                             ? static_cast<const tensor::SparseCompressedData *>(input->sparse_data().get())
                             : nullptr;
  if (name == "SparseTensorValues") {
    if (input->is_sparse() && !input->is_coalesced()) {
      MS_EXCEPTION(RuntimeError) << "Cannot access values of an uncoalesced COO Tensor; call coalesce() first.";
    }
    auto output = DetachedAlias(coo != nullptr ? coo->values() : compressed->values());
    output->set_version(input->version());
    return output;
  }
  const auto index = GetValue<int64_t>(args[1]);
  TensorPtr component;
  if (index == 0 && input->is_sparse()) component = coo->indices();
  if (index == 1 && input->is_sparse()) component = coo->values();
  if (index == 2 && input->is_sparse_csr()) component = compressed->compressed_indices();
  if (index == 3 && input->is_sparse_csr()) component = compressed->plain_indices();
  if (component != nullptr) {
    auto output = DetachedAlias(component);
    output->set_version(input->version());
    return output;
  }
  MS_EXCEPTION(TypeError) << "Component accessor is incompatible with " << tensor::TensorLayoutName(input->layout());
}

TensorPtr Execute(const std::string &name, const ValuePtrList &args, const TensorPtr &prepared = nullptr,
                  bool dynamic = false) {
  if (name == "SparseTensorMakeCoo" || name == "SparseTensorMakeCsr") {
    return MakeSparseTensor(name, args);
  }
  auto input = AsTensor(args[0]);
  if (name == "SparseTensorResize" && !GetValue<bool>(args[4])) return ResizeCoo(input, args);
  if (name == "SparseTensorDetach") return DetachedAlias(input);
  if (name == "SparseTensorValues" || name == "SparseTensorComponent") {
    return SparseComponentAlias(name, input, args);
  }
  if (name == "SparseTensorCoalesce" && input->is_sparse() && input->is_coalesced()) return input;
  std::string plugin_name = IsSparseTensorOp(name) ? "Sparse" + name.substr(std::string("SparseTensor").size()) : name;
  auto plugin_args = args;
  if (name == "InplaceZero") plugin_name = "SparseZero";
  if (name == "InplaceCopy") {
    plugin_name = "SparseCopy";
    plugin_args.resize(2);
  }
  auto output = PluginCall(plugin_name, plugin_args, prepared, dynamic);
  if (name == "SparseTensorResize" || name == "InplaceZero" || name == "InplaceCopy") {
    // Commit only after plugin validation, execution and result copying succeeded.
    // Explicit shape copy and shared component bindings; no implicit Tensor copy.
    if (output != input) input->SetSparseStorage(ShapeVector(output->shape()), output->sparse_data());
    // InplaceZero/Copy use their existing autograd/version path. Resize is not differentiable.
    if (name == "SparseTensorResize") input->BumpVersion();
    return input;
  }
  return output;
}

TensorPtr AllocateSparseComponent(TypeId dtype, const ShapeVector &shape) {
  auto output = tensor::from_spec_fast(dtype, shape, device::DeviceType::kCPU);
  output->set_need_pipeline_sync(true);
  return output;
}

TypeId UnaryOutputType(const std::string &name, const ValuePtrList &args, const TensorPtr &input) {
  auto dtype = input->data_type();
  if (name == "Cast" || (name == "ZerosLikeExt" && !args[1]->isa<None>())) {
    dtype = static_cast<TypeId>(GetValue<int64_t>(args[1]));
  }
  if (name == "Muls" || name == "MulScalar") {
    const auto scalar_type = args[1]->isa<FP32Imm>() || args[1]->isa<FP64Imm>() ? kNumberTypeFloat32 : kNumberTypeInt64;
    dtype = ops::PromoteTensorScalarType(dtype, scalar_type);
  }
  return dtype;
}

TensorPtr PrepareUnaryOutput(const TensorPtr &input, TypeId dtype, bool empty) {
  if (input->is_sparse()) {
    const auto &data = static_cast<const tensor::SparseCooTensorData &>(*input->sparse_data());
    auto indices_shape = data.indices()->shape();
    auto values_shape = data.values()->shape();
    if (empty) {
      indices_shape[1] = 0;
      values_shape[0] = 0;
    }
    return std::make_shared<tensor::Tensor>(
      input->shape(), std::make_shared<tensor::SparseCooTensorData>(
                        AllocateSparseComponent(kNumberTypeInt64, indices_shape),
                        AllocateSparseComponent(dtype, values_shape), input->shape(), empty || input->is_coalesced()));
  }
  const auto &data = static_cast<const tensor::SparseCompressedData &>(*input->sparse_data());
  auto indices_shape = data.plain_indices()->shape();
  auto values_shape = data.values()->shape();
  if (empty) {
    indices_shape.back() = 0;
    values_shape[data.batch_dim()] = 0;
  }
  auto index_type = data.plain_indices()->data_type();
  return std::make_shared<tensor::Tensor>(
    input->shape(), std::make_shared<tensor::SparseCompressedData>(
                      input->layout(), AllocateSparseComponent(index_type, data.compressed_indices()->shape()),
                      AllocateSparseComponent(index_type, indices_shape), AllocateSparseComponent(dtype, values_shape),
                      input->shape()));
}

// Infer only metadata here. Input contents are consumed in the ordinary backend
// queue, after preceding producers. Operations with data-dependent nnz use the
// existing CPU dynamic-output synchronization in RunLayoutOp instead.
TensorPtr PrepareOutput(const std::string &name, const ValuePtrList &args) {
  auto input = AsTensor(args[0]);
  if (name == "InplaceAddExt") return input;
  if (name == "InplaceCopy" && input->is_sparse_csr()) {
    auto source = AsTensor(args[1]);
    if (input->shape() == source->shape() && input->nnz() == source->nnz()) return input;
    return nullptr;
  }
  if (name == "SparseTensorToDense") return AllocateSparseComponent(input->data_type(), input->shape());
  if (name == "Add" || name == "AddExt") {
    auto other = AsTensor(args[1]);
    if (input->has_sparse_storage() == other->has_sparse_storage()) return nullptr;
    if (input->shape() != other->shape()) MS_EXCEPTION(ValueError) << "Sparse addition requires equal shapes.";
    auto dtype = ops::PromoteType(input->data_type(), other->data_type(), name);
    return AllocateSparseComponent(dtype, input->shape());
  }
  const bool empty = name == "ZerosLike" || name == "ZerosLikeExt";
  if (name != "Neg" && name != "Clone" && name != "Cast" && name != "Muls" && name != "MulScalar" && !empty) {
    return nullptr;
  }
  const auto dtype = UnaryOutputType(name, args, input);
  return PrepareUnaryOutput(input, dtype, empty);
}

TensorPtr AllocateCooOutput(const ShapeVector &shape, int64_t sparse_dim, int64_t nnz, TypeId dtype) {
  if (sparse_dim < 0 || sparse_dim > static_cast<int64_t>(shape.size())) {
    MS_EXCEPTION(ValueError) << "Invalid COO sparse dimension.";
  }
  ShapeVector values_shape{nnz};
  values_shape.insert(values_shape.end(), shape.begin() + sparse_dim, shape.end());
  return std::make_shared<tensor::Tensor>(
    shape, std::make_shared<tensor::SparseCooTensorData>(AllocateSparseComponent(kNumberTypeInt64, {sparse_dim, nnz}),
                                                         AllocateSparseComponent(dtype, values_shape), shape));
}

TensorPtr AllocateCsrOutput(const ShapeVector &shape, int64_t nnz, TypeId dtype, TypeId index_type) {
  if (shape.size() != 2 || shape[0] == std::numeric_limits<int64_t>::max()) {
    MS_EXCEPTION(ValueError) << "CSR requires two-dimensional scalar input.";
  }
  return std::make_shared<tensor::Tensor>(
    shape, std::make_shared<tensor::SparseCompressedData>(
             Layout::kSparseCsr, AllocateSparseComponent(index_type, {shape[0] + 1}),
             AllocateSparseComponent(index_type, {nnz}), AllocateSparseComponent(dtype, {nnz}), shape));
}

int64_t SparseDim(const TensorPtr &value) {
  return value->is_sparse() ? static_cast<const tensor::SparseCooTensorData &>(*value->sparse_data()).sparse_dim() : 2;
}

TensorPtr AllocateSameLayout(const TensorPtr &pattern, int64_t nnz, TypeId dtype) {
  if (pattern->is_sparse()) return AllocateCooOutput(pattern->shape(), SparseDim(pattern), nnz, dtype);
  const auto &data = static_cast<const tensor::SparseCompressedData &>(*pattern->sparse_data());
  return AllocateCsrOutput(pattern->shape(), nnz, dtype, data.plain_indices()->data_type());
}

TensorPtr PrepareZeroOutput(const TensorPtr &input) {
  if (input->is_sparse()) return AllocateSameLayout(input, 0, input->data_type());
  const auto &data = static_cast<const tensor::SparseCompressedData &>(*input->sparse_data());
  auto plain = DetachedAlias(data.plain_indices());
  auto values = DetachedAlias(data.values());
  plain->set_shape({0});
  values->set_shape({0});
  return std::make_shared<tensor::Tensor>(
    input->shape(), std::make_shared<tensor::SparseCompressedData>(
                      input->layout(), DetachedAlias(data.compressed_indices()), plain, values, input->shape()));
}

TensorPtr PrepareResizeOutput(const TensorPtr &input, const ValuePtrList &args) {
  const auto shape = GetValue<ShapeVector>(args[1]);
  const auto dim = GetValue<int64_t>(args[2]);
  const auto dense_dim = GetValue<int64_t>(args[3]);
  if (dim < 0 || dense_dim < 0 || dim > static_cast<int64_t>(shape.size()) ||
      dense_dim != static_cast<int64_t>(shape.size()) - dim) {
    MS_EXCEPTION(ValueError) << "Sparse and dense dimensions must match the requested shape.";
  }
  return AllocateCooOutput(shape, dim, 0, input->data_type());
}

TensorPtr PrepareCooConversion(const TensorPtr &input, const ValuePtrList &args) {
  const auto dim = GetValue<int64_t>(args[1]);
  int64_t capacity = input->has_sparse_storage() ? input->nnz() : 1;
  if (!input->has_sparse_storage()) {
    if (dim < 0 || dim > static_cast<int64_t>(input->shape().size())) {
      MS_EXCEPTION(ValueError) << "Invalid sparse dimension.";
    }
    for (int64_t i = 0; i < dim; ++i) {
      const auto size = input->shape()[i];
      if (size != 0 && capacity > std::numeric_limits<int64_t>::max() / size) {
        MS_EXCEPTION(ValueError) << "Sparse capacity overflow.";
      }
      capacity *= size;
    }
  }
  return AllocateCooOutput(input->shape(), dim, capacity, input->data_type());
}

TensorPtr PrepareSparseAdd(const std::string &name, const TensorPtr &input, const ValuePtrList &args) {
  auto other = AsTensor(args[1]);
  if (input->nnz() > std::numeric_limits<int64_t>::max() - other->nnz()) {
    MS_EXCEPTION(ValueError) << "Sparse capacity overflow.";
  }
  auto dtype = ops::PromoteType(input->data_type(), other->data_type(), name);
  if (input->is_sparse_csr()) {
    const auto &left = static_cast<const tensor::SparseCompressedData &>(*input->sparse_data());
    const auto &right = static_cast<const tensor::SparseCompressedData &>(*other->sparse_data());
    auto index_type = left.plain_indices()->data_type() == right.plain_indices()->data_type()
                        ? left.plain_indices()->data_type()
                        : kNumberTypeInt64;
    return AllocateCsrOutput(input->shape(), input->nnz() + other->nnz(), dtype, index_type);
  }
  return AllocateSameLayout(input, input->nnz() + other->nnz(), dtype);
}

int64_t SparseBroadcastCapacity(const TensorPtr &pattern, const ShapeVector &shape, size_t dim) {
  const auto leading = shape.size() - pattern->shape().size();
  auto capacity = pattern->nnz();
  for (size_t i = 0; i < dim; ++i) {
    const auto old_size = i < leading ? 1 : pattern->shape()[i - leading];
    if (old_size == 1 && shape[i] != 1) {
      if (shape[i] != 0 && capacity > std::numeric_limits<int64_t>::max() / shape[i]) {
        MS_EXCEPTION(ValueError) << "Sparse broadcast capacity overflow.";
      }
      capacity *= shape[i];
    }
  }
  return capacity;
}

TensorPtr PrepareSparseMul(const TensorPtr &input, const ValuePtrList &args) {
  auto other = AsTensor(args[1]);
  auto pattern = input->has_sparse_storage() ? input : other;
  const auto dtype = input->shape().empty()   ? ops::PromoteTensorScalarType(other->data_type(), input->data_type())
                     : other->shape().empty() ? ops::PromoteTensorScalarType(input->data_type(), other->data_type())
                                              : ops::PromoteType(input->data_type(), other->data_type(), "Mul");
  const auto &left = input->shape();
  const auto &right = other->shape();
  ShapeVector shape(std::max(left.size(), right.size()), 1);
  for (size_t i = 0; i < shape.size(); ++i) {
    const auto a = i < left.size() ? left[left.size() - 1 - i] : 1;
    const auto b = i < right.size() ? right[right.size() - 1 - i] : 1;
    if (a != b && a != 1 && b != 1) MS_EXCEPTION(ValueError) << "Sparse multiply shapes cannot broadcast.";
    shape[shape.size() - 1 - i] = a == 1 ? b : a;
  }
  if (pattern->is_sparse_csr()) {
    const auto &data = static_cast<const tensor::SparseCompressedData &>(*pattern->sparse_data());
    return AllocateCsrOutput(shape, pattern->nnz(), dtype, data.plain_indices()->data_type());
  }
  const auto dim = SparseDim(pattern) + shape.size() - pattern->shape().size();
  const auto capacity = SparseBroadcastCapacity(pattern, shape, dim);
  return AllocateCooOutput(shape, dim, capacity, dtype);
}

TensorPtr PrepareTransposeOutput(const TensorPtr &input, const ValuePtrList &args) {
  auto shape = input->shape();
  auto first = GetValue<int64_t>(args[1]);
  auto second = GetValue<int64_t>(args[2]);
  if (first < 0) first += shape.size();
  if (second < 0) second += shape.size();
  if (first < 0 || second < 0 || first >= SparseDim(input) || second >= SparseDim(input)) {
    MS_EXCEPTION(ValueError) << "Transpose requires two sparse dimensions.";
  }
  std::swap(shape[first], shape[second]);
  return AllocateCooOutput(shape, SparseDim(input), input->nnz(), input->data_type());
}

// Like dense NonZero/MaskedSelect, allocate capacity from metadata, then publish
// the concrete component shapes before fulfilling the existing frontend future.
TensorPtr PrepareDynamicOutput(const std::string &name, const ValuePtrList &args) {
  auto input = AsTensor(args[0]);
  if (name == "InplaceZero") return PrepareZeroOutput(input);
  if (name == "InplaceCopy") {
    auto source = AsTensor(args[1]);
    return AllocateSameLayout(source, source->nnz(), input->data_type());
  }
  if (name == "SparseTensorResize") return PrepareResizeOutput(input, args);
  if (name == "SparseTensorToCoo") return PrepareCooConversion(input, args);
  if (name == "SparseTensorToCsr") {
    if (input->shape().size() != 2) MS_EXCEPTION(ValueError) << "CSR requires two-dimensional scalar input.";
    return AllocateCsrOutput(input->shape(), input->has_sparse_storage() ? input->nnz() : input->DataSize(),
                             input->data_type(), kNumberTypeInt64);
  }
  if (name == "SparseTensorCoalesce") return AllocateSameLayout(input, input->nnz(), input->data_type());
  if (name == "SparseTensorMask") {
    auto mask = AsTensor(args[1]);
    return AllocateSameLayout(mask, mask->nnz(), input->data_type());
  }
  if (name == "Add" || name == "AddExt") return PrepareSparseAdd(name, input, args);
  if (name == "Mul") return PrepareSparseMul(input, args);
  if (name == "SparseTensorTranspose") return PrepareTransposeOutput(input, args);
  MS_EXCEPTION(TypeError) << "Missing sparse output inference for " << name;
}

}  // namespace

bool HasSparseValue(const ValuePtr &value) {
  if (value == nullptr) return false;
  if (value->isa<tensor::Tensor>()) return value->cast<TensorPtr>()->has_sparse_storage();
  if (value->isa<ValueSequence>()) {
    const auto &elements = value->cast<ValueSequencePtr>()->value();
    return std::any_of(elements.begin(), elements.end(), HasSparseValue);
  }
  return false;
}
bool IsSparseTensorOp(const std::string &name) { return kSparseOps.count(name) != 0; }
bool HasLayoutKernel(const std::string &name) { return IsSparseTensorOp(name) || kExistingOps.count(name) != 0; }

TensorPtr RunLayoutOp(const std::string &name, device::DeviceType device, const ValuePtrList &args) {
  if (device != device::DeviceType::kCPU || !HasLayoutKernel(name)) {
    MS_EXCEPTION(TypeError) << name << " has no registered sparse Tensor implementation on "
                            << device::GetDeviceNameByType(device);
  }
  ValidateLayoutSignature(name, args);
  RequireGradGuard no_nested_grad(false);
  auto input = AsTensor(args[0]);
  if (name == "SparseTensorMakeCoo" || name == "SparseTensorMakeCsr" || name == "SparseTensorDetach" ||
      name == "SparseTensorValues" || name == "SparseTensorComponent") {
    return Execute(name, args);
  }
  if (name == "SparseTensorCoalesce" && input->is_sparse() && input->is_coalesced()) return input;
  if (name == "SparseTensorToCsr" && input->is_sparse_csr()) return input;
  if (name == "SparseTensorToCoo" && input->is_sparse() &&
      GetValue<int64_t>(args[1]) ==
        static_cast<const tensor::SparseCooTensorData &>(*input->sparse_data()).sparse_dim()) {
    return input;
  }
  auto output = PrepareOutput(name, args);
  if (output != nullptr) {
    output->set_need_pipeline_sync(true);
    PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([name, args, output]() {
      RequireGradGuard no_nested_grad(false);
      (void)Execute(name, args, output);
    }));
    return output;
  }
  // Match CPU NonZero/MaskedSelect: drain preceding work before a computation
  // whose actual output component shapes are needed by the frontend.
  runtime::Pipeline::Get().WaitForward();
  if (name == "SparseTensorResize" && !GetValue<bool>(args[4])) return Execute(name, args);
  return Execute(name, args, PrepareDynamicOutput(name, args), true);
}
}  // namespace mindspore::kernel::pyboost
