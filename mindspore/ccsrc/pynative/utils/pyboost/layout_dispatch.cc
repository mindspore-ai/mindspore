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
#include <future>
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
const std::unordered_set<std::string> kSparseOps{
  "SparseTensorToDenseGrad", "SparseTensorConvertGrad", "SparseTensorMakeCoo",   "SparseTensorMakeCsr",
  "SparseTensorCoalesce",    "SparseTensorValues",      "SparseTensorComponent", "SparseTensorToDense",
  "SparseTensorToCoo",       "SparseTensorToCsr",       "SparseTensorMask",      "SparseTensorGatherValues",
  "SparseTensorValuesGrad",  "SparseTensorMaskGrad",    "SparseTensorResize",    "SparseTensorTranspose",
  "SparseTensorDetach"};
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
    {"SparseTensorGatherValues", {kAnyTensor, kSparse}},
    {"SparseTensorValuesGrad", {kDense, kSparse}},
    {"SparseTensorMaskGrad", {kDense | kCoo, kDense | kCoo, kCoo}},
    {"SparseTensorToDenseGrad", {kAnyTensor, kSparse, kNonTensor}},
    {"SparseTensorConvertGrad", {kAnyTensor, kAnyTensor}},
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
  if (api == nullptr || api->version != MS_SPARSE_BRIDGE_VERSION || api->struct_size < sizeof(MsSparseBridgeV1) ||
      api->supports == nullptr || api->execute == nullptr || api->describe == nullptr || api->copy_result == nullptr ||
      api->release == nullptr) {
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
      for (const auto &component : tensor->sparse_components()) {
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
  tensor::SparseTensorData data;
  data.layout = static_cast<Layout>(desc.layout);
  for (uint64_t i = 0; i < desc.component_count; ++i) {
    if (desc.components[i].layout != 0) MS_EXCEPTION(RuntimeError) << "Nested sparse components are unsupported.";
  }
  data.values = AllocateResult(desc.components[desc.component_count - 1]);
  data.indices = AllocateResult(desc.components[desc.component_count - 2]);
  if (desc.layout == 2) data.compressed_indices = AllocateResult(desc.components[0]);
  data.sparse_dim = desc.layout == 1 ? data.indices->shape().at(0) : 2;
  data.dense_dim = static_cast<int64_t>(shape.size()) - data.sparse_dim;
  data.coalesced = desc.coalesced != 0;
  auto output = std::make_shared<tensor::Tensor>(dtype, shape, nullptr);
  output->SetSparseData(shape, data);
  return output;
}

TensorPtr PluginCall(const std::string &name, const ValuePtrList &values) {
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
  auto output = AllocateResult(spec);
  // target.desc is consumed through the C ABI function pointer immediately below.
  // cppcheck-suppress unreadVariable
  TensorDescriptor target(output);
  if (api.copy_result(result.get(), &target.desc, error.data(), error.size()) != 0) {
    MS_EXCEPTION(RuntimeError) << "Sparse output copy failed: " << error.data();
  }
  return output;
}

TensorPtr Execute(const std::string &name, const ValuePtrList &args) {
  if (name == "SparseTensorMakeCoo" || name == "SparseTensorMakeCsr") {
    const bool coo = name == "SparseTensorMakeCoo";
    auto shape = GetValue<ShapeVector>(args[coo ? 2 : 3]);
    tensor::SparseTensorData data;
    data.layout = coo ? Layout::kSparseCoo : Layout::kSparseCsr;
    data.indices = DetachedAlias(AsTensor(args[coo ? 0 : 1]));
    data.values = DetachedAlias(AsTensor(args[coo ? 1 : 2]));
    if (!coo) data.compressed_indices = DetachedAlias(AsTensor(args[0]));
    if (coo && data.indices->shape().size() != 2) MS_EXCEPTION(ValueError) << "COO indices must have rank 2.";
    data.sparse_dim = coo ? data.indices->shape()[0] : 2;
    data.dense_dim = static_cast<int64_t>(shape.size()) - data.sparse_dim;
    data.coalesced = coo && GetValue<bool>(args[3]);
    auto out = std::make_shared<tensor::Tensor>(data.values->data_type(), shape, nullptr);
    out->SetSparseData(shape, data);
    if (GetValue<bool>(args[4])) (void)PluginCall("SparseValidate", {out, args[4]});
    return out;
  }
  auto input = AsTensor(args[0]);
  if (name == "SparseTensorDetach") return DetachedAlias(input);
  if (name == "SparseTensorValues" || name == "SparseTensorComponent") {
    if (!input->has_sparse_storage()) MS_EXCEPTION(TypeError) << name << " requires sparse Tensor input.";
    auto data = input->sparse_data();
    if (name == "SparseTensorValues") {
      if (input->is_sparse() && !input->is_coalesced()) {
        MS_EXCEPTION(RuntimeError) << "Cannot access values of an uncoalesced COO Tensor; call coalesce() first.";
      }
      auto output = DetachedAlias(data->values);
      output->set_user_data<tensor::Tensor>("unified_sparse_component_base", input);
      return output;
    }
    const auto index = GetValue<int64_t>(args[1]);
    TensorPtr component;
    if (index == 0 && input->is_sparse()) component = data->indices;
    if (index == 1 && input->is_sparse()) component = data->values;
    if (index == 2 && input->is_sparse_csr()) component = data->compressed_indices;
    if (index == 3 && input->is_sparse_csr()) component = data->indices;
    if (component != nullptr) {
      auto output = DetachedAlias(component);
      // Raw accessors remain detached but retain the storage-alias provenance.
      output->set_user_data<tensor::Tensor>("unified_sparse_component_base", input);
      return output;
    }
    MS_EXCEPTION(TypeError) << "Component accessor is incompatible with " << tensor::TensorLayoutName(input->layout());
  }
  if (name == "SparseTensorCoalesce" && input->is_sparse() && input->is_coalesced()) return input;
  if (name == "SparseTensorResize" && input->requires_grad()) {
    MS_EXCEPTION(RuntimeError) << "Cannot resize a Tensor that requires gradients.";
  }
  std::string plugin_name = IsSparseTensorOp(name) ? "Sparse" + name.substr(std::string("SparseTensor").size()) : name;
  auto plugin_args = args;
  if (name == "InplaceZero") plugin_name = "SparseZero";
  if (name == "InplaceCopy") {
    plugin_name = "SparseCopy";
    plugin_args.resize(2);
  }
  auto output = PluginCall(plugin_name, plugin_args);
  if (name == "SparseTensorResize" || name == "InplaceZero" || name == "InplaceCopy") {
    // Commit only after plugin validation, execution and result copying succeeded.
    input->SetSparseData(output->shape(), *output->sparse_data());
    // InplaceZero/Copy use their existing autograd/version path. Resize is not differentiable.
    if (name == "SparseTensorResize") input->BumpVersion();
    return input;
  }
  return output;
}
}  // namespace

TensorPtr MakeSparseZero(TypeId dtype, const ShapeVector &shape, const tensor::SparseTensorMeta &meta,
                         device::DeviceType device) {
  if (device != device::DeviceType::kCPU) MS_EXCEPTION(TypeError) << "Sparse zero gradients currently require CPU.";
  if (meta.sparse_dim < 0 || meta.dense_dim < 0 ||
      meta.sparse_dim + meta.dense_dim != static_cast<int64_t>(shape.size())) {
    MS_EXCEPTION(ValueError) << "Invalid sparse zero-gradient metadata.";
  }
  tensor::SparseTensorData data;
  data.layout = meta.layout;
  data.sparse_dim = meta.sparse_dim;
  data.dense_dim = meta.dense_dim;
  ShapeVector value_shape{0};
  value_shape.insert(value_shape.end(), shape.begin() + meta.sparse_dim, shape.end());
  data.values = tensor::from_spec_fast(dtype, value_shape, device);
  if (meta.layout == Layout::kSparseCoo) {
    data.indices = tensor::from_spec_fast(kNumberTypeInt64, {meta.sparse_dim, 0}, device);
    data.coalesced = true;
  } else if (meta.layout == Layout::kSparseCsr && shape.size() == 2) {
    if (shape[0] < 0 || shape[0] == std::numeric_limits<int64_t>::max()) {
      MS_EXCEPTION(ValueError) << "Invalid CSR row count.";
    }
    data.indices = tensor::from_spec_fast(meta.index_dtype, {0}, device);
    data.compressed_indices = tensor::from_spec_fast(meta.index_dtype, {shape[0] + 1}, device);
    if (meta.index_dtype == kNumberTypeInt32) {
      std::fill_n(static_cast<int32_t *>(data.compressed_indices->data_c()), shape[0] + 1, 0);
    } else if (meta.index_dtype == kNumberTypeInt64) {
      std::fill_n(static_cast<int64_t *>(data.compressed_indices->data_c()), shape[0] + 1, 0);
    } else {
      MS_EXCEPTION(TypeError) << "CSR indices must be int32 or int64.";
    }
  } else {
    MS_EXCEPTION(TypeError) << "Unsupported zero-gradient layout.";
  }
  auto output = std::make_shared<tensor::Tensor>(dtype, shape, nullptr);
  output->SetSparseData(shape, data);
  return output;
}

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
  // The actual computation runs in the existing device-task order. The local
  // future publishes dynamic nnz and bound components; no resolver-wide barrier.
  auto promise = std::make_shared<std::promise<TensorPtr>>();
  auto result = promise->get_future();
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([name, args, promise]() {
    try {
      RequireGradGuard no_nested_grad(false);
      promise->set_value(Execute(name, args));
    } catch (...) {
      promise->set_exception(std::current_exception());
    }
  }));
  GilReleaseWithCheck no_gil;
  return result.get();
}
}  // namespace mindspore::kernel::pyboost
