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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_dynamic_quant.h"
#include <memory>
#include <string>
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/acl_ir/acl_convert.h"
#include "kernel/ascend/aclnn/pyboost_impl/aclnn_tensor_wrapper.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"

namespace mindspore::kernel::pyboost {
namespace {
enum class QuantApi { kBase, kV2, kV3, kV4 };

bool HasApi(const std::string &name) {
  return device::ascend::GetOpApiFunc(name.c_str()) != nullptr &&
         device::ascend::GetOpApiFunc((name + "GetWorkspaceSize").c_str()) != nullptr;
}

QuantApi SelectApi(const std::string &mode, float maximum) {
  static const bool has_v2 = HasApi("aclnnDynamicQuantV2");
  static const bool has_v3 = HasApi("aclnnDynamicQuantV3");
  static const bool has_v4 = HasApi("aclnnDynamicQuantV4");
  if (!has_v2) {
    return QuantApi::kBase;
  }
  if (!has_v3 && !has_v4) {
    return QuantApi::kV2;
  }
  if (maximum != 0.0f) {
    if (!has_v4) {
      MS_LOG(EXCEPTION) << "For 'NpuDynamicQuant', dst_type_max requires aclnnDynamicQuantV4.";
    }
    return QuantApi::kV4;
  }
  if (mode == "pertoken") {
    return QuantApi::kV2;
  }
  if (!has_v3) {
    MS_LOG(EXCEPTION) << "For 'NpuDynamicQuant', quant_mode requires aclnnDynamicQuantV3.";
  }
  return has_v4 ? QuantApi::kV4 : QuantApi::kV3;
}
}  // namespace

std::tuple<tensor::TensorPtr, tensor::TensorPtr> NpuDynamicQuantAscendCustomize(
  const tensor::TensorPtr &input, const std::optional<tensor::TensorPtr> &smooth_scales,
  const std::optional<tensor::TensorPtr> &group_index, const Int64ImmPtr &dst_type, const StringImmPtr &quant_mode,
  const FP32ImmPtr &dst_type_max) {
  const auto mode = GetValue<std::string>(quant_mode);
  const auto maximum = GetValue<float>(dst_type_max);
  const auto api = SelectApi(mode, maximum);
  const auto effective_mode = api == QuantApi::kBase ? std::make_shared<StringImm>("pertoken") : quant_mode;
  auto outputs = InferOutput<2>(prim::kPrimNpuDynamicQuant, input, smooth_scales, group_index, dst_type, effective_mode,
                                dst_type_max);
  TensorToDevice(input, smooth_scales, group_index);
  TensorMalloc(outputs);
  // The packed int4 kernel writes int32 words. HiFloat8 uses a uint8 carrier with a distinct ACL type.
  const auto dtype = static_cast<TypeId>(GetValue<int64_t>(dst_type));
  const auto acl_type = device::ascend::AclConverter::ConvertType(dtype == kNumberTypeInt4 ? kNumberTypeInt32 : dtype);
  const auto dst = static_cast<int64_t>(acl_type);
  const device::ascend::AclTensorWrapper y = {std::get<0>(outputs), acl_type};
  const auto &scale = std::get<1>(outputs);
  const std::optional<tensor::TensorPtr> offset;
  constexpr bool symmetric = true;
  switch (api) {
    case QuantApi::kV4:
      DISPATCH_ACLNN(aclnnDynamicQuantV4, input, smooth_scales, group_index, dst, symmetric, mode.c_str(), maximum, y,
                     scale, offset);
      break;
    case QuantApi::kV3:
      DISPATCH_ACLNN(aclnnDynamicQuantV3, input, smooth_scales, group_index, dst, symmetric, mode.c_str(), y, scale,
                     offset);
      break;
    case QuantApi::kV2:
      DISPATCH_ACLNN(aclnnDynamicQuantV2, input, smooth_scales, group_index, dst, y, scale, offset);
      break;
    case QuantApi::kBase:
      DISPATCH_ACLNN(aclnnDynamicQuant, input, smooth_scales, y, scale);
      break;
  }
  return outputs;
}
}  // namespace mindspore::kernel::pyboost
