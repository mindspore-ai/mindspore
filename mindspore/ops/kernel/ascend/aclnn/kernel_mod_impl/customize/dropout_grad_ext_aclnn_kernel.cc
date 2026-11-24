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
#include "kernel/ascend/aclnn/kernel_mod_impl/customize/dropout_grad_ext_aclnn_kernel.h"
#include "kernel/ascend/aclnn/dropout_generator.h"
#include "kernel/ascend/aclnn/random_generator_kernel.h"
#include "utils/value_utils.h"
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore {
namespace kernel {
namespace dropout_grad_ext {
void DropoutGradExtAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &, const std::vector<KernelTensor *> &) {}

bool DropoutGradExtAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                  const std::vector<KernelTensor *> &workspace,
                                  const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  if (inputs[kIndex0]->size() == 0) return true;
  const auto p = GetScalarCastValue<double>(
    "dropout_grad_ext", ops::FetchRealScalar(device::ascend::ConvertKernelTensor<ScalarPtr>(inputs[kIndex2])));
  if (p == 0.0) {
    LAUNCH_RANDOM_OP("aclnnInplaceCopy", device_context_, stream_ptr, outputs[kIndex0], inputs[kIndex0]);
  } else if (p == 1.0) {
    auto zero = std::make_shared<FP32Imm>(0.f)->cast<ScalarPtr>();
    LAUNCH_RANDOM_OP("aclnnInplaceFillScalar", device_context_, stream_ptr, outputs[kIndex0], zero);
  } else if (UseDropoutV3Grad()) {
    const double scale = 1.0 / (1.0 - p);
    LAUNCH_RANDOM_OP("aclnnDropoutV3Grad", device_context_, stream_ptr, inputs[kIndex0], inputs[kIndex1], scale,
                     outputs[kIndex0]);
  } else {
    LAUNCH_RANDOM_OP("aclnnDropoutDoMask", device_context_, stream_ptr, inputs[kIndex0], inputs[kIndex1], p,
                     outputs[kIndex0]);
  }
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(DropoutGradExt, DropoutGradExtAscend);
}  // namespace dropout_grad_ext
}  // namespace kernel
}  // namespace mindspore
