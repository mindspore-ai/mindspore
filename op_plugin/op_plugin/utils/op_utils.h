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

#ifndef MS_PLUGIN_OP_UTILS_H_
#define MS_PLUGIN_OP_UTILS_H_

// Marker for ops that compute output shapes at runtime (compute depend ops).
// Use REGISTER_COMPUTE_DEPEND_OP(OpName) at file scope to enable precise scanning.
// Register a compute depend op name for CMake auto-discovery.
// Usage: REGISTER_COMPUTE_DEPEND_OP(BincountExt)
#define REGISTER_COMPUTE_DEPEND_OP(op_name)

#include <torch/extension.h>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "kernel/cpu/op_plugin/custom_kernel_input_info.h"

namespace op_plugin {
/// \brief TypeId defines data type identifiers.
enum TypeId : int {
  kTypeUnknown = 0,
  //
  // Meta types.
  //
  kMetaTypeBegin = kTypeUnknown,
  kMetaTypeType,  // Type
  kMetaTypeAny,
  kMetaTypeObject,
  kMetaTypeTypeType,  // TypeType
  kMetaTypeProblem,
  kMetaTypeExternal,
  kMetaTypeNone,
  kMetaTypeNull,
  kMetaTypeEllipsis,
  kMetaTypeEnd,
  //
  // Object types
  //
  kObjectTypeBegin = kMetaTypeEnd,
  kObjectTypeNumber,
  kObjectTypeString,
  kObjectTypeList,
  kObjectTypeTuple,
  kObjectTypeSlice,
  kObjectTypeKeyword,
  kObjectTypeTensorType,
  kObjectTypeRowTensorType,
  kObjectTypeCOOTensorType,
  kObjectTypeUndeterminedType,
  kObjectTypeClass,
  kObjectTypeDictionary,
  kObjectTypeFunction,
  kObjectTypeJTagged,
  kObjectTypeSymbolicKeyType,
  kObjectTypeEnvType,
  kObjectTypeRefKey,
  kObjectTypeRef,
  kObjectTypeEnd,
  //
  // Number Types
  //
  kNumberTypeBegin = kObjectTypeEnd,
  kNumberTypeBool,
  kNumberTypeInt,
  kNumberTypeInt8,
  kNumberTypeInt16,
  kNumberTypeInt32,
  kNumberTypeInt64,
  kNumberTypeUInt,
  kNumberTypeUInt8,
  kNumberTypeUInt16,
  kNumberTypeUInt32,
  kNumberTypeUInt64,
  kNumberTypeFloat,
  kNumberTypeFloat16,
  kNumberTypeFloat32,
  kNumberTypeFloat64,
  kNumberTypeBFloat16,
  kNumberTypeFloat8E4M3FN,
  kNumberTypeFloat8E5M2,
  kNumberTypeHiFloat8,
  kNumberTypeDouble,
  kNumberTypeComplex,
  kNumberTypeComplex64,
  kNumberTypeComplex128,
  kNumberTypeInt4,
  kNumberTypeGLUInt,
  kNumberTypeEnd,
  //
  // Monad Types
  //
  kMonadTypeBegin = kNumberTypeEnd,
  kObjectTypeMonad,
  kObjectTypeUMonad,
  kObjectTypeIOMonad,
  kMonadTypeEnd,
  //
  // Sparse Types
  //
  kSparseTypeBegin = kMonadTypeEnd,
  kObjectTypeCSRTensorType,
  kObjectTypeSparseTensorType,
  kObjectTypeMapTensorType,
  kSparseTypeEnd,
  // New types should placed at the end of enum,
  // in order to keep fit with the type of existing model on the lite side.
};
std::vector<at::Tensor> ConvertToATenTensors(int nparam, void **params, int *ndims, int64_t **shapes,
                                             const char **dtypes, void *extra, c10::DeviceType device_type = c10::kCPU);

// The integrated plugin and MindSpore must share the same virtual interface and
// output layout. String contents cross this boundary through GetStrInputData.
using KernelInputInfo = mindspore::kernel::op_plugin::KernelInputInfo;
using TensorLayout = mindspore::kernel::op_plugin::OpPluginTensorStorageInfo;
using OpPluginOutputShapeInfo = mindspore::kernel::op_plugin::OpPluginOutputShapeInfo;
void EnsureOutputShapeInfo(KernelInputInfo &info, size_t num_outputs);
void SetComputedOutputShape(KernelInputInfo &info, size_t idx, const std::vector<int64_t> &shape);

void output_memcpy(void *output, const torch::Tensor &t);

class KernelInputUtils {
 public:
  explicit KernelInputUtils(KernelInputInfo &input_info) : input_info_(input_info) {}
  ~KernelInputUtils() = default;
  bool IsNoneInput(size_t idx);
  bool IsScalarInput(size_t idx);
  bool GetBoolInput(size_t idx);
  c10::optional<bool> GetOptionalBoolInput(size_t idx);
  int64_t GetIntInput(size_t idx);
  c10::optional<int64_t> GetOptionalIntInput(size_t idx);
  double GetFloatInput(size_t idx);
  c10::optional<double> GetOptionalFloatInput(size_t idx);
  std::string GetStringInput(size_t idx);
  std::vector<int64_t> GetIntVecInput(size_t idx);
  std::vector<double> GetFloatVecInput(size_t idx);
  std::vector<std::vector<int64_t>> GetInt2DVecInput(size_t idx);
  std::vector<std::vector<double>> GetFloat2DVecInput(size_t idx);
  at::Scalar GetScalarInput(size_t idx);
  c10::optional<at::Scalar> GetOptionalScalarInput(size_t idx);
  // Returns the plugin-owned CPU Generator bound to the generator input at idx.
  at::Generator *GetGeneratorInput(size_t idx);
  at::ScalarType GetScalarTypeInput(size_t idx);
  c10::optional<at::ScalarType> GetOptionalScalarTypeInput(size_t idx);

 private:
  KernelInputInfo &input_info_;
};
}  // namespace op_plugin
#endif  //  MS_PLUGIN_OP_UTILS_H_
