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
#include "kernel/ascend/aclnn/kernel_mod_impl/customize/broadcastto_aclnn_kernel.h"
#include <vector>
#include "view/broadcast_to_strides_calc.h"

namespace mindspore {
namespace kernel {
namespace broadcastto {
namespace {
bool NeedsInplaceCopy(TypeId dtype) {
  switch (dtype) {
    case kNumberTypeFloat64:
    case kNumberTypeComplex64:
    case kNumberTypeComplex128:
    case kNumberTypeInt16:
    case kNumberTypeUInt16:
    case kNumberTypeUInt32:
    case kNumberTypeUInt64:
    case kNumberTypeFloat8E4M3FN:
    case kNumberTypeFloat8E5M2:
    case kNumberTypeHiFloat8:
      return true;
    default:
      return false;
  }
}

KernelTensorPtr MakeBroadcastToView(KernelTensor *input, const ShapeVector &shape) {
  const auto &input_shape = input->GetShapeVector();
  const auto &storage = input->tensor_storage_info();
  const auto &strides = storage == nullptr ? ops::GetOriStrides(input_shape) : storage->strides;
  auto view = input->CloneKernelTensor();
  view->SetShapeVector(shape);
  view->set_tensor_storage_info(ops::BroadCastToStrideCalc(input_shape, strides, storage, shape)[0]);
  return view;
}
}  // namespace

void BroadcastToAclnnKernelMod::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                                 const std::vector<KernelTensor *> &outputs) {
  ClearOpsWorkSpaceList();
  auto input = inputs[kIndex0];
  auto output = outputs[kIndex0];
  shape_ = output->GetShapeVector();
  input_view_ = NeedsInplaceCopy(input->dtype_id()) ? MakeBroadcastToView(input, shape_) : nullptr;
  if (input_view_ != nullptr) {
    GetWorkspaceForResizeInplaceCopy(output, input_view_.get());
  } else {
    GetWorkspaceForResize(input, shape_, output);
  }
}

bool BroadcastToAclnnKernelMod::Launch(const std::vector<KernelTensor *> &inputs,
                                       const std::vector<KernelTensor *> &workspace,
                                       const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  if (input_view_ != nullptr) {
    input_view_->set_device_ptr(inputs[kIndex0]->device_ptr());
    RunOpInplaceCopy(stream_ptr, workspace, outputs[kIndex0], input_view_.get());
  } else {
    RunOp(stream_ptr, workspace, inputs[kIndex0], shape_, outputs[kIndex0]);
  }
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(BroadcastTo, BroadcastToAclnnKernelMod);
}  // namespace broadcastto
}  // namespace kernel
}  // namespace mindspore
