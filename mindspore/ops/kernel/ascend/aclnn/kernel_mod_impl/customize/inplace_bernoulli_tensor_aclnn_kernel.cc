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
#include "kernel/ascend/aclnn/kernel_mod_impl/customize/inplace_bernoulli_tensor_aclnn_kernel.h"
#include <vector>
#include "kernel/ascend/aclnn/random_generator_kernel.h"
#include "ir/tensor.h"
#include "kernel/ascend/acl_ir/acl_helper.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace kernel {
namespace inplace_bernoulli_tensor {

void InplaceBernoulliTensorAclnnKernelMod::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                                            const std::vector<KernelTensor *> &outputs) {}

bool InplaceBernoulliTensorAclnnKernelMod::Launch(const std::vector<KernelTensor *> &inputs,
                                                  const std::vector<KernelTensor *> &workspace,
                                                  const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  if (inputs[kIndex0]->size() == 0) {
    return true;
  }
  auto gen = KernelGenerator(inputs.at(2), device_context_->device_context_key().device_id_);
  auto state = gen->PhiloxEngineInputs(12);
  LAUNCH_RANDOM_OP(op_type_, device_context_, stream_ptr, inputs[kIndex0], inputs[kIndex1], state.seed, state.offset);
  return true;
}
MS_ACLNN_KERNEL_FACTORY_REG(InplaceBernoulliTensor, InplaceBernoulliTensorAclnnKernelMod);
}  // namespace inplace_bernoulli_tensor
}  // namespace kernel
}  // namespace mindspore
