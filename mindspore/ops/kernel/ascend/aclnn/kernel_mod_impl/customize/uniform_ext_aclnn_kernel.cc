/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "kernel/ascend/aclnn/kernel_mod_impl/customize/uniform_ext_aclnn_kernel.h"
#include <utility>
#include <algorithm>
#include <vector>
#include <map>
#include <memory>
#include <functional>
#include "kernel/ascend/aclnn/random_generator_kernel.h"
#include "ir/tensor.h"
#include "kernel/ascend/acl_ir/acl_helper.h"
#include "kernel/ascend/acl_ir/op_api_convert.h"
#include "abstract/ops/primitive_infer_map.h"
#include "plugin/ascend/res_manager/symbol_interface/acl_rt_symbol.h"
#include "plugin/ascend/res_manager/symbol_interface/symbol_utils.h"

namespace mindspore {
namespace kernel {
namespace uniform_ext {
double GetDoubleFromTensor(KernelTensor *tensor) {
  auto dtype_id = tensor->dtype_id();
  switch (dtype_id) {
    case kNumberTypeBool:
      return static_cast<double>(tensor->GetValueWithCheck<bool>());
    case kNumberTypeInt32:
      return static_cast<double>(tensor->GetValueWithCheck<int32_t>());
    case kNumberTypeInt64:
      return static_cast<double>(tensor->GetValueWithCheck<int64_t>());
    case kNumberTypeFloat32:
      return static_cast<double>(tensor->GetValueWithCheck<float>());
    case kNumberTypeFloat64:
      return static_cast<double>(tensor->GetValueWithCheck<double>());
    default:
      MS_EXCEPTION(TypeError) << "Unsupported dtype_id: " << dtype_id;
  }
}

void UniformExtAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                        const std::vector<KernelTensor *> &outputs) {}

bool UniformExtAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                              const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  a_ = GetDoubleFromTensor(inputs[kIndex1]);
  b_ = GetDoubleFromTensor(inputs[kIndex2]);

  MS_EXCEPTION_IF_NULL(stream_ptr);
  if (inputs[0]->size() != 0) {
    auto status = CALL_ASCEND_API(aclrtMemcpyAsync, outputs[0]->device_ptr(), outputs[0]->size(),
                                  inputs[0]->device_ptr(), inputs[0]->size(), ACL_MEMCPY_DEVICE_TO_DEVICE, stream_ptr);
    if (status != ACL_SUCCESS) {
      MS_LOG(EXCEPTION) << "UniformExtAscend Launch and call rtMemcpyAsync failed, ret = 0x" << status;
    }
  }
  auto gen = KernelGenerator(inputs.at(3), device_context_->device_context_key().device_id_);
  EnsurePytorchRandomModeInitialized();
  auto state = gen->PhiloxEngineInputs(RandomIncrement(outputs[kIndex0]));
  LAUNCH_RANDOM_OP(op_type_, device_context_, stream_ptr, outputs[kIndex0], a_, b_, state.seed, state.offset);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(UniformExt, UniformExtAscend);
}  // namespace uniform_ext
}  // namespace kernel
}  // namespace mindspore
