/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "kernel/ascend/aclnn/kernel_mod_impl/customize/dropout_ext_aclnn_kernel.h"
#include "kernel/ascend/aclnn/dropout_generator.h"
#include "kernel/ascend/aclnn/random_generator_kernel.h"
#include "utils/value_utils.h"
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore {
namespace kernel {
namespace dropout_ext {
void DropoutExtAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &, const std::vector<KernelTensor *> &) {}

bool DropoutExtAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                              const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  auto input = inputs[kIndex0];
  if (input->size() == 0) return true;
  auto p = GetScalarCastValue<double>(
    "dropout_ext", ops::FetchRealScalar(device::ascend::ConvertKernelTensor<ScalarPtr>(inputs[kIndex1])));
  auto gen = KernelGenerator(inputs[kIndex2], device_context_->device_context_key().device_id_);
  auto state = gen->PhiloxEngineInputs(DropoutIncrement(input->GetShapeVector()));
  if (ascend_soc::IsAclnnOnly()) {
    LAUNCH_RANDOM_OP("aclnnDropoutV3", device_context_, stream_ptr, input, nullptr, p, state.seed, state.offset,
                     outputs[kIndex0], outputs[kIndex1]);
  } else {
    LAUNCH_RANDOM_OP("aclnnDropoutGenMaskV2", device_context_, stream_ptr, input->GetShapeVector(), p, state.seed,
                     state.offset, input->dtype_id(), outputs[kIndex1]);
    LAUNCH_RANDOM_OP("aclnnDropoutDoMask", device_context_, stream_ptr, input, outputs[kIndex1], p, outputs[kIndex0]);
  }
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(DropoutExt, DropoutExtAscend);
}  // namespace dropout_ext
}  // namespace kernel
}  // namespace mindspore
