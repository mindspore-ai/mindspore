/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#include "utils/op_utils.h"
#include <torch/extension.h>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <cstring>
#include <optional>

namespace op_plugin {
extern "C" int OpPluginGetConfiguredThreads();

namespace {
void EnsureAtenThreadsConfiguredForCurrentThread() {
  const int configured_threads = OpPluginGetConfiguredThreads();
  if (configured_threads <= 0) {
    return;
  }
  static thread_local int applied_threads = 0;
  if (applied_threads == configured_threads) {
    return;
  }
  at::set_num_threads(configured_threads);
  applied_threads = configured_threads;
}
}  // namespace

namespace {
// Supported data types mapping
const std::unordered_map<std::string, c10::ScalarType> kSupportedTypes{{"uint8", c10::ScalarType::Byte},
                                                                       {"int8", c10::ScalarType::Char},
                                                                       {"int16", c10::ScalarType::Short},
                                                                       {"int32", c10::ScalarType::Int},
                                                                       {"int64", c10::ScalarType::Long},
                                                                       {"float16", c10::ScalarType::Half},
                                                                       {"float32", c10::ScalarType::Float},
                                                                       {"float64", c10::ScalarType::Double},
                                                                       {"bool", c10::ScalarType::Bool},
                                                                       {"bfloat16", c10::ScalarType::BFloat16},
                                                                       {"complex64", c10::ScalarType::ComplexFloat},
                                                                       {"complex128", c10::ScalarType::ComplexDouble}};

const std::unordered_set<TypeId> kIntegerScalarTypes{
  kNumberTypeInt,   kNumberTypeInt8,   kNumberTypeInt16,  kNumberTypeInt32,  kNumberTypeInt64, kNumberTypeUInt,
  kNumberTypeUInt8, kNumberTypeUInt16, kNumberTypeUInt32, kNumberTypeUInt64, kNumberTypeInt4,
};

const std::unordered_set<TypeId> kFloatScalarTypes{
  kNumberTypeFloat,        kNumberTypeFloat16,    kNumberTypeFloat32,  kNumberTypeFloat64, kNumberTypeBFloat16,
  kNumberTypeFloat8E4M3FN, kNumberTypeFloat8E5M2, kNumberTypeHiFloat8, kNumberTypeDouble,
};

bool IsIntegerScalarType(TypeId dtype) { return kIntegerScalarTypes.count(dtype) > 0; }

bool IsFloatScalarType(TypeId dtype) { return kFloatScalarTypes.count(dtype) > 0; }

// Build shape string for error messages
std::string BuildShapeString(int ndim, const int64_t *shape) {
  std::string shape_str = "[";
  for (int j = 0; j < ndim; j++) {
    if (j > 0) shape_str += ", ";
    shape_str += std::to_string(shape[j]);
  }
  shape_str += "]";
  return shape_str;
}

// Build supported types string for error messages
std::string BuildSupportedTypesString() {
  std::string supported_types_str = "Supported types: ";
  bool first = true;
  for (const auto &pair : kSupportedTypes) {
    if (!first) {
      supported_types_str += ", ";
    }
    supported_types_str += pair.first;
    first = false;
  }
  return supported_types_str;
}

// Validate and build shape vector
std::vector<int64_t> BuildShapeVector(int ndim, const int64_t *shape, int index) {
  std::vector<int64_t> size;
  size.reserve(ndim);

  for (int j = 0; j < ndim; j++) {
    if (shape[j] < 0) {
      std::string shape_str = BuildShapeString(ndim, shape);
      std::string error_msg =
        "Invalid shape detected at index " + std::to_string(index) + ": negative dimension found in shape " + shape_str;
      throw std::runtime_error(error_msg);
    }
    size.push_back(shape[j]);
  }

  return size;
}

// Convert dtype string to ScalarType with caching
c10::ScalarType ConvertDtypeString(const std::string &dtype_str, int ndim, const int64_t *shape, int index) {
  static thread_local std::unordered_map<std::string, c10::ScalarType> dtype_cache;

  auto cache_it = dtype_cache.find(dtype_str);
  if (cache_it != dtype_cache.end()) {
    return cache_it->second;
  }

  auto type_it = kSupportedTypes.find(dtype_str);
  if (type_it == kSupportedTypes.end()) {
    std::string shape_str = BuildShapeString(ndim, shape);
    std::string supported_types_str = BuildSupportedTypesString();
    std::string error_msg = "Unsupported data type: '" + dtype_str + "' at index " + std::to_string(index) +
                            " with shape " + shape_str + ". " + supported_types_str;
    throw std::runtime_error(error_msg);
  }

  c10::ScalarType type = type_it->second;
  dtype_cache[dtype_str] = type;
  return type;
}

// Create tensor options for the given device and dtype
at::TensorOptions CreateTensorOptions(c10::DeviceType device_type, c10::ScalarType dtype) {
  static const at::TensorOptions kCpuOptions = at::TensorOptions().device(c10::kCPU);
  static const at::TensorOptions kCudaOptions = at::TensorOptions().device(c10::kCUDA);

  if (device_type == c10::kCPU) {
    return kCpuOptions.dtype(dtype);
  } else if (device_type == c10::kCUDA) {
    return kCudaOptions.dtype(dtype);
  } else {
    return at::TensorOptions().dtype(dtype).device(device_type);
  }
}

// Create tensor from blob, handling layout and strides if present
at::Tensor CreateTensorFromBlob(void *base_ptr, const std::vector<int64_t> &size, c10::ScalarType dtype,
                                const std::optional<TensorLayout> &layout_opt, at::TensorOptions options) {
  static const auto kNoopDeleter = [](void *) {};

  if (layout_opt.has_value()) {
    const auto &layout = layout_opt.value();

    // Adjust base pointer if storage offset is non-zero
    if (layout.storage_offset != 0) {
      const size_t elem_size = c10::scalarTypeToTypeMeta(dtype).itemsize();
      base_ptr =
        static_cast<void *>(static_cast<char *>(base_ptr) + layout.storage_offset * static_cast<ptrdiff_t>(elem_size));
    }

    // Use strides if available
    if (!layout.strides.empty()) {
      at::Tensor tensor = at::from_blob(base_ptr, size, layout.strides, kNoopDeleter, options);
      return tensor.defined() ? tensor : at::Tensor();
    }
  }

  // Default: create tensor without strides
  at::Tensor tensor = at::from_blob(base_ptr, size, options);
  return tensor.defined() ? tensor : at::Tensor();
}

}  // anonymous namespace

std::vector<at::Tensor> ConvertToATenTensors(int nparam, void **params, int *ndims, int64_t **shapes,
                                             const char **dtypes, void *extra, c10::DeviceType device_type) {
  EnsureAtenThreadsConfiguredForCurrentThread();
  std::vector<at::Tensor> tensors;
  tensors.reserve(nparam);

  auto input_info = static_cast<KernelInputInfo *>(extra);
  const auto input_size = static_cast<int>(input_info->GetInputSize());

  for (int i = 0; i < nparam; i++) {
    // Handle non-tensor data ("none" type) and invalid inputs
    if (dtypes[i] == nullptr || ndims[i] < 0 || std::string(dtypes[i]) == "none") {
      tensors.emplace_back();
      continue;
    }

    // Build and validate shape vector
    std::vector<int64_t> size = BuildShapeVector(ndims[i], shapes[i], i);

    // Convert dtype string to ScalarType
    std::string dtype_str(dtypes[i]);
    c10::ScalarType dtype = ConvertDtypeString(dtype_str, ndims[i], shapes[i], i);

    // Create tensor options
    at::TensorOptions options = CreateTensorOptions(device_type, dtype);

    // Get layout if available
    const auto &layout_opt = i < input_size ? input_info->GetInputTensorLayout(static_cast<size_t>(i)) : std::nullopt;

    // Create tensor from blob
    at::Tensor tensor = CreateTensorFromBlob(params[i], size, dtype, layout_opt, options);
    tensors.push_back(tensor);
  }

  return tensors;
}

void output_memcpy(void *output, const torch::Tensor &t) { memcpy(output, t.data_ptr(), t.element_size() * t.numel()); }

// Ensure output shape info exists and sized for the expected number of outputs.
// Allocates the shape info on first use and expands vectors when needed.
void EnsureOutputShapeInfo(KernelInputInfo &info, size_t num_outputs) {
  auto *out = info.GetOutputShapeInfo();
  if (out == nullptr) {
    auto ptr = std::make_unique<OpPluginOutputShapeInfo>();
    out = ptr.get();
    info.SetOutputShapeInfo(std::move(ptr));
  }
  if (out->output_shapes.size() < num_outputs) {
    out->output_shapes.resize(num_outputs);
    out->shape_calculated.resize(num_outputs, false);
  }
}

void SetComputedOutputShape(KernelInputInfo &info, size_t idx, const std::vector<int64_t> &shape) {
  auto *out = info.GetOutputShapeInfo();
  if (!out) return;
  if (idx >= out->output_shapes.size()) {
    out->output_shapes.resize(idx + 1);
    out->shape_calculated.resize(idx + 1, false);
  }
  out->output_shapes[idx] = shape;
  out->shape_calculated[idx] = true;
}

bool KernelInputUtils::IsNoneInput(size_t idx) {
  auto input_dtype = static_cast<TypeId>(input_info_.GetInputTypeId(idx));
  if (input_dtype == kMetaTypeNone) {
    return true;
  }
  return false;
}

bool KernelInputUtils::IsScalarInput(size_t idx) { return input_info_.IsScalarInput(idx); }

bool KernelInputUtils::GetBoolInput(size_t idx) { return input_info_.GetBoolInput(idx); }

c10::optional<bool> KernelInputUtils::GetOptionalBoolInput(size_t idx) {
  if (IsNoneInput(idx)) {
    return c10::nullopt;
  }
  return input_info_.GetBoolInput(idx);
}

at::Generator *KernelInputUtils::GetGeneratorInput(size_t idx) {
  void *handle = input_info_.GetGeneratorInput(idx);
  TORCH_CHECK(handle != nullptr, "Expected a CPU Generator for input ", idx);
  return static_cast<at::Generator *>(handle);
}

int64_t KernelInputUtils::GetIntInput(size_t idx) { return input_info_.GetIntInput(idx); }

c10::optional<int64_t> KernelInputUtils::GetOptionalIntInput(size_t idx) {
  if (IsNoneInput(idx)) {
    return c10::nullopt;
  }
  return input_info_.GetIntInput(idx);
}

double KernelInputUtils::GetFloatInput(size_t idx) { return input_info_.GetFloatInput(idx); }

c10::optional<double> KernelInputUtils::GetOptionalFloatInput(size_t idx) {
  if (IsNoneInput(idx)) {
    return c10::nullopt;
  }
  return input_info_.GetFloatInput(idx);
}

std::string KernelInputUtils::GetStringInput(size_t idx) {
  size_t length = 0;
  const char *data = input_info_.GetStrInputData(idx, &length);
  return std::string(data, length);
}

std::vector<int64_t> KernelInputUtils::GetIntVecInput(size_t idx) { return input_info_.GetIntVecInput(idx); }

std::vector<double> KernelInputUtils::GetFloatVecInput(size_t idx) { return input_info_.GetFloatVecInput(idx); }

std::vector<std::vector<int64_t>> KernelInputUtils::GetInt2DVecInput(size_t idx) {
  return input_info_.GetInt2DVecInput(idx);
}

std::vector<std::vector<double>> KernelInputUtils::GetFloat2DVecInput(size_t idx) {
  return input_info_.GetFloat2DVecInput(idx);
}

at::Scalar KernelInputUtils::GetScalarInput(size_t idx) {
  auto input_dtype = static_cast<TypeId>(input_info_.GetInputTypeId(idx));
  if (input_dtype == kNumberTypeBool) {
    return at::Scalar(input_info_.GetBoolInput(idx));
  }
  // Integer-like scalars. MindSpore side provides int64_t via GetIntInput (may include implicit casts).
  if (IsIntegerScalarType(input_dtype)) {
    return at::Scalar(input_info_.GetIntInput(idx));
  }
  // Float-like scalars. MindSpore side provides float via GetFloatInput (may include implicit casts).
  if (IsFloatScalarType(input_dtype)) {
    return at::Scalar(input_info_.GetFloatInput(idx));
  }
  throw std::runtime_error(
    "Convert MS Scalar to at::Scalar error, unsupported Scalar type enum num:" + std::to_string(input_dtype) + ".");
}

c10::optional<at::Scalar> KernelInputUtils::GetOptionalScalarInput(size_t idx) {
  if (IsNoneInput(idx)) {
    return c10::nullopt;
  }
  return GetScalarInput(idx);
}

at::ScalarType KernelInputUtils::GetScalarTypeInput(size_t idx) {
  auto dtype_value = GetIntInput(idx);
  switch (dtype_value) {
    case kNumberTypeBool:
      return at::ScalarType::Bool;
    case kNumberTypeInt:
      return at::ScalarType::Int;
    case kNumberTypeInt8:
      return at::ScalarType::Char;
    case kNumberTypeInt16:
      return at::ScalarType::Short;
    case kNumberTypeInt32:
      return at::ScalarType::Int;
    case kNumberTypeInt64:
      return at::ScalarType::Long;
    case kNumberTypeUInt8:
      return at::ScalarType::Byte;
    case kNumberTypeFloat:
      return at::ScalarType::Float;
    case kNumberTypeFloat16:
      return at::ScalarType::Half;
    case kNumberTypeFloat32:
      return at::ScalarType::Float;
    case kNumberTypeFloat64:
      return at::ScalarType::Double;
    case kNumberTypeBFloat16:
      return at::ScalarType::BFloat16;
    case kNumberTypeDouble:
      return at::ScalarType::Double;
    case kNumberTypeComplex:
      return at::ScalarType::ComplexFloat;
    case kNumberTypeComplex64:
      return at::ScalarType::ComplexFloat;
    case kNumberTypeComplex128:
      return at::ScalarType::ComplexDouble;
    default:
      throw std::runtime_error(
        "Convert MS dtype to at::ScalarType error, unsupported dtype enum num:" + std::to_string(dtype_value) + ".");
  }
}

c10::optional<at::ScalarType> KernelInputUtils::GetOptionalScalarTypeInput(size_t idx) {
  if (IsNoneInput(idx)) {
    return c10::nullopt;
  }
  return GetScalarTypeInput(idx);
}
}  // namespace op_plugin
