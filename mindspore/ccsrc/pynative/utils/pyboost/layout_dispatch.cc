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
TensorPtr AllocateResult(const Desc &desc) {
  if (desc.version != MS_SPARSE_BRIDGE_VERSION || desc.struct_size < sizeof(Desc) || desc.ndim > 64 ||
      (desc.ndim != 0 && desc.shape == nullptr))
    MS_EXCEPTION(RuntimeError) << "Invalid plugin output spec.";
  ShapeVector shape;
  if (desc.ndim != 0) shape.assign(desc.shape, desc.shape + desc.ndim);
  for (auto dim : shape)
    if (dim < 0) MS_EXCEPTION(RuntimeError) << "Unresolved sparse output dimension.";
  auto dtype = BridgeType(desc.dtype);
  if (desc.layout == 0) return tensor::from_spec_fast(dtype, shape, device::DeviceType::kCPU);
  if ((desc.layout != 1 && desc.layout != 2) || desc.components == nullptr ||
      desc.component_count != (desc.layout == 1 ? 2 : 3)) {
    MS_EXCEPTION(RuntimeError) << "Invalid sparse output components.";
  }
  for (uint64_t i = 0; i < desc.component_count; ++i) {
    if (desc.components[i].layout != 0) MS_EXCEPTION(RuntimeError) << "Nested sparse components are unsupported.";
  }
  auto values = AllocateResult(desc.components[desc.component_count - 1]);
  auto indices = AllocateResult(desc.components[desc.component_count - 2]);
  if (values->data_type() != dtype) MS_EXCEPTION(RuntimeError) << "Sparse result dtype must match values dtype.";
  if (desc.layout == 1) {
    return std::make_shared<tensor::Tensor>(
      shape, std::make_shared<tensor::SparseCooTensorData>(indices, values, shape, desc.coalesced != 0));
  }
  return std::make_shared<tensor::Tensor>(
    shape, std::make_shared<tensor::SparseCompressedData>(Layout::kSparseCsr, AllocateResult(desc.components[0]),
                                                          indices, values, shape));
}

TensorPtr PluginCall(const std::string &name, const ValuePtrList &values, const TensorPtr &output = nullptr) {
  const auto &api = Bridge();
  if (!api.supports(name.c_str())) MS_EXCEPTION(TypeError) << "CPU sparse plugin does not support " << name;
  std::vector<std::unique_ptr<TensorDescriptor>> owners;
  std::vector<ShapeVector> lists(values.size());
  std::vector<std::string> strings(values.size());
  std::vector<Arg> args(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    const auto &value = values[i];
    if (value->isa<tensor::Tensor>()) {
      owners.push_back(std::make_unique<TensorDescriptor>(AsTensor(value)));
      args[i].kind = 1;
      args[i].tensor = &owners.back()->desc;
    } else if (value->isa<ValueSequence>()) {
      lists[i] = GetValue<ShapeVector>(value);
      args[i].kind = 4;
      args[i].integers = lists[i].data();
      args[i].count = lists[i].size();
    } else if (value->isa<Int64Imm>()) {
      args[i].kind = 2;
      args[i].integer = GetValue<int64_t>(value);
    } else if (value->isa<BoolImm>()) {
      args[i].kind = 2;
      args[i].integer = GetValue<bool>(value);
    } else if (value->isa<FP32Imm>()) {
      args[i].kind = 3;
      args[i].real = GetValue<float>(value);
    } else if (value->isa<FP64Imm>()) {
      args[i].kind = 3;
      args[i].real = GetValue<double>(value);
    } else if (!value->isa<None>()) {
      MS_EXCEPTION(TypeError) << "Unsupported sparse plugin argument " << value->ToString();
    }
  }
  if (name == "Cast" || (name == "ZerosLikeExt" && !values[1]->isa<None>())) {
    strings[1] = TypeIdToString(static_cast<TypeId>(GetValue<int64_t>(values[1])), true);
    args[1].kind = 5;
    args[1].text = strings[1].c_str();
  }
  std::array<char, 4096> error{};
  if (output != nullptr && api.struct_size >= sizeof(MsSparseBridgeV1) && api.execute_out != nullptr) {
    // Descriptor members are consumed by the external C ABI function pointer.
    // cppcheck-suppress unreadVariable
    TensorDescriptor target(output);
    if (api.execute_out(name.c_str(), args.data(), args.size(), &target.desc, error.data(), error.size()) != 0) {
      MS_EXCEPTION(RuntimeError) << "CPU sparse " << name << ": " << error.data();
    }
    return output;
  }
  void *raw = nullptr;
  auto status = api.execute(name.c_str(), args.data(), args.size(), &raw, error.data(), error.size());
  std::unique_ptr<void, decltype(api.release)> result(raw, api.release);
  if (status != 0) MS_EXCEPTION(RuntimeError) << "CPU sparse " << name << ": " << error.data();
  if (name == "InplaceAddExt" || name == "SparseValidate") return AsTensor(values[0]);
  Desc spec{};
  spec.version = MS_SPARSE_BRIDGE_VERSION;
  spec.struct_size = sizeof(Desc);
  if (api.describe(result.get(), &spec, error.data(), error.size()) != 0) {
    MS_EXCEPTION(RuntimeError) << "Sparse output description failed: " << error.data();
  }
  auto destination = output == nullptr ? AllocateResult(spec) : output;
  // target.desc is consumed through the C ABI function pointer immediately below.
  // cppcheck-suppress unreadVariable
  TensorDescriptor target(destination);
  if (api.copy_result(result.get(), &target.desc, error.data(), error.size()) != 0) {
    MS_EXCEPTION(RuntimeError) << "Sparse output copy failed: " << error.data();
  }
  return destination;
}

TensorPtr Execute(const std::string &name, const ValuePtrList &args, const TensorPtr &prepared = nullptr) {
  if (name == "SparseTensorMakeCoo" || name == "SparseTensorMakeCsr") {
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
      data = std::make_shared<tensor::SparseCompressedData>(Layout::kSparseCsr, DetachedAlias(AsTensor(args[0])),
                                                            indices, values, shape);
    }
    auto out = std::make_shared<tensor::Tensor>(shape, std::move(data));
    if (GetValue<bool>(args[4])) {
      runtime::Pipeline::Get().WaitForward();
      (void)PluginCall("SparseValidate", {out, args[4]});
    }
    return out;
  }
  auto input = AsTensor(args[0]);
  if (name == "SparseTensorDetach") return DetachedAlias(input);
  if (name == "SparseTensorValues" || name == "SparseTensorComponent") {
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
  if (name == "SparseTensorCoalesce" && input->is_sparse() && input->is_coalesced()) return input;
  std::string plugin_name = IsSparseTensorOp(name) ? "Sparse" + name.substr(std::string("SparseTensor").size()) : name;
  auto plugin_args = args;
  if (name == "InplaceZero") plugin_name = "SparseZero";
  if (name == "InplaceCopy") {
    plugin_name = "SparseCopy";
    plugin_args.resize(2);
  }
  auto output = PluginCall(plugin_name, plugin_args, prepared);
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

// Infer only metadata here. Input contents are consumed in the ordinary backend
// queue, after preceding producers. Operations with data-dependent nnz use the
// existing CPU dynamic-output synchronization in RunLayoutOp instead.
TensorPtr PrepareOutput(const std::string &name, const ValuePtrList &args) {
  auto input = AsTensor(args[0]);
  auto allocate = [](TypeId dtype, const ShapeVector &shape) {
    auto output = tensor::from_spec_fast(dtype, shape, device::DeviceType::kCPU);
    output->set_need_pipeline_sync(true);
    return output;
  };
  if (name == "InplaceAddExt") return input;
  if (name == "InplaceCopy" && input->is_sparse_csr()) {
    auto source = AsTensor(args[1]);
    if (input->shape() == source->shape() && input->nnz() == source->nnz()) return input;
    return nullptr;
  }
  if (name == "SparseTensorToDense") return allocate(input->data_type(), input->shape());
  if (name == "Add" || name == "AddExt") {
    auto other = AsTensor(args[1]);
    if (input->has_sparse_storage() == other->has_sparse_storage()) return nullptr;
    if (input->shape() != other->shape()) MS_EXCEPTION(ValueError) << "Sparse addition requires equal shapes.";
    auto dtype = ops::PromoteType(input->data_type(), other->data_type(), name);
    return allocate(dtype, input->shape());
  }
  const bool empty = name == "ZerosLike" || name == "ZerosLikeExt";
  if (name != "Neg" && name != "Clone" && name != "Cast" && name != "Muls" && name != "MulScalar" && !empty) {
    return nullptr;
  }
  auto dtype = input->data_type();
  if (name == "Cast" || (name == "ZerosLikeExt" && !args[1]->isa<None>())) {
    dtype = static_cast<TypeId>(GetValue<int64_t>(args[1]));
  }
  if (name == "Muls" || name == "MulScalar") {
    const auto scalar_type = args[1]->isa<FP32Imm>() || args[1]->isa<FP64Imm>() ? kNumberTypeFloat32 : kNumberTypeInt64;
    dtype = ops::PromoteTensorScalarType(dtype, scalar_type);
  }
  if (input->is_sparse()) {
    const auto &data = static_cast<const tensor::SparseCooTensorData &>(*input->sparse_data());
    auto indices_shape = data.indices()->shape();
    auto values_shape = data.values()->shape();
    if (empty) {
      indices_shape[1] = 0;
      values_shape[0] = 0;
    }
    return std::make_shared<tensor::Tensor>(
      input->shape(), std::make_shared<tensor::SparseCooTensorData>(allocate(kNumberTypeInt64, indices_shape),
                                                                    allocate(dtype, values_shape), input->shape(),
                                                                    empty || input->is_coalesced()));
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
                      input->layout(), allocate(index_type, data.compressed_indices()->shape()),
                      allocate(index_type, indices_shape), allocate(dtype, values_shape), input->shape()));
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
  return Execute(name, args);
}
}  // namespace mindspore::kernel::pyboost
